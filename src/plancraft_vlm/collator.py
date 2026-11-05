"""Tokenize prompt and assistant target separately (HW3 style) with per-token loss weights.

Labels are -100 on the prompt. Assistant tokens get weight 1.0 in the `read` bucket and
`lambda_act` in the `act` bucket, which starts at the `Action:` token (B) or at the first
answer token (A/C) and includes the closing <|im_end|>. Sequences are never truncated.
"""
from pathlib import Path
import torch
from PIL import Image
from .prompts import build_messages, target_segments

IGNORE = -100


class SequenceTooLong(ValueError):
    pass


class VLMEncoder:
    def __init__(self, processor, condition, data_root=None, lambda_act=1.0, max_len=2048):
        """`data_root` holds one directory per split (data/v1/train, data/v1/val); images resolve per row."""
        self.processor, self.tokenizer = processor, processor.tokenizer
        self.condition, self.lambda_act, self.max_len = condition, float(lambda_act), max_len
        self.data_root = Path(data_root) if data_root else None
        self.end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.image_pad_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self._image_tokens = None

    def prompt_text(self, row):
        inventory = row["inventory"] if self.condition == "C" else None
        messages = build_messages(row["target"], row["history"], self.condition, inventory)
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def load_image(self, row):
        return Image.open(self.data_root / row["split"] / row["image"]).convert("RGB")

    def target_ids(self, row):
        ids, weights = [], []
        for bucket, text in target_segments(row, self.condition):
            seg = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            ids += seg
            weights += [self.lambda_act if bucket == "act" else 1.0] * len(seg)
        return ids + [self.end_id], weights + [self.lambda_act]

    def image_tokens(self, row):
        """Image placeholder expansion is fixed for 704x664 screenshots; measured once from a real image."""
        if self._image_tokens is None:
            grid = self.processor.image_processor(images=[self.load_image(row)], return_tensors="pt")["image_grid_thw"]
            self._image_tokens = int(grid.prod()) // self.processor.image_processor.merge_size ** 2
        return self._image_tokens

    def length(self, row):
        """Exact sequence length without running the image processor on every row."""
        prompt = len(self.tokenizer(self.prompt_text(row), add_special_tokens=False)["input_ids"])
        if self.condition != "C":
            prompt += self.image_tokens(row) - 1
        return prompt + len(self.target_ids(row)[0])

    def encode(self, row):
        images = [self.load_image(row)] if self.condition != "C" else None
        enc = self.processor(text=[self.prompt_text(row)], images=images, return_tensors="pt")
        prompt_ids = enc["input_ids"][0].tolist()
        answer_ids, answer_weights = self.target_ids(row)
        input_ids = prompt_ids + answer_ids
        if len(input_ids) > self.max_len:
            raise SequenceTooLong(f"{row['task_id']} step {row['step']}: {len(input_ids)} > max_len {self.max_len}")
        item = {"input_ids": torch.tensor(input_ids),
                "labels": torch.tensor([IGNORE] * len(prompt_ids) + answer_ids),
                "loss_weights": torch.tensor([0.0] * len(prompt_ids) + answer_weights)}
        if images:
            item["pixel_values"], item["image_grid_thw"] = enc["pixel_values"], enc["image_grid_thw"]
        return item


class VLMCollator:
    """Right-pads encoded rows into a batch; rows are raw steps.jsonl dicts."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.pad_id = encoder.tokenizer.pad_token_id

    def __call__(self, rows):
        items = [self.encoder.encode(r) for r in rows]
        width = max(len(i["input_ids"]) for i in items)

        def pad(key, value):
            return torch.stack([torch.cat([i[key], torch.full((width - len(i[key]),), value, dtype=i[key].dtype)])
                                for i in items])
        batch = {"input_ids": pad("input_ids", self.pad_id), "labels": pad("labels", IGNORE),
                 "loss_weights": pad("loss_weights", 0.0),
                 "attention_mask": torch.stack([torch.arange(width) < len(i["input_ids"]) for i in items]).long()}
        if "pixel_values" in items[0]:
            batch["pixel_values"] = torch.cat([i["pixel_values"] for i in items])
            batch["image_grid_thw"] = torch.cat([i["image_grid_thw"] for i in items])
        return batch


def check_lengths(rows, encoder):
    """Fail before training if any example exceeds max_len; returns the length list for plotting."""
    lengths = [encoder.length(r) for r in rows]
    worst = max(range(len(rows)), key=lengths.__getitem__)
    if lengths[worst] > encoder.max_len:
        r = rows[worst]
        raise SequenceTooLong(f"{sum(l > encoder.max_len for l in lengths)} examples exceed max_len {encoder.max_len}; "
                              f"worst {r['task_id']} step {r['step']} = {lengths[worst]} tokens")
    return lengths


def segmentation_mismatches(rows, encoder):
    """Rows where separately tokenized target segments differ from joint tokenization of the target text."""
    bad = []
    for r in rows:
        joint = encoder.tokenizer("".join(t for _, t in target_segments(r, encoder.condition)),
                                  add_special_tokens=False)["input_ids"] + [encoder.end_id]
        if joint != encoder.target_ids(r)[0]:
            bad.append((r["task_id"], r["step"]))
    return bad
