"""LoRA SFT with HF Trainer and a weighted token loss normalized over the whole effective batch."""
import inspect
import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F
import transformers
from transformers import Trainer, TrainingArguments

from .collator import IGNORE, VLMCollator, VLMEncoder, check_lengths
from .config import resolve
from .data import StepDataset
from .freeze import frozen_steps

# The weighted normalization hooks into Trainer internals; fail loudly if they move.
assert transformers.__version__ == "4.57.1", f"WeightedLossTrainer is verified on transformers 4.57.1, found {transformers.__version__}"
assert list(inspect.signature(Trainer._get_num_items_in_batch).parameters) == ["self", "batch_samples", "device"]


def weighted_token_loss(logits, labels, weights):
    """Sum of w_t * CE_t over labelled tokens (causal shift applied); also returns the weight sum."""
    logits, labels, weights = logits[:, :-1].float(), labels[:, 1:], weights[:, 1:]
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=IGNORE,
                         reduction="none").view_as(labels)
    weights = weights * labels.ne(IGNORE)
    return (ce * weights).sum(), weights.sum()


class WeightedLossTrainer(Trainer):
    """loss = sum(w * CE) / sum(w) across all gradient-accumulation micro-batches of one optimizer step.

    `num_items_in_batch` is replaced by the total loss weight of the step, and
    `model_accepts_loss_kwargs=True` stops Trainer from dividing again by the accumulation count.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = True

    def _get_num_items_in_batch(self, batch_samples, device):
        if not batch_samples or "loss_weights" not in batch_samples[0]:
            return None
        total = sum((b["loss_weights"] * b["labels"].ne(IGNORE))[:, 1:].sum() for b in batch_samples).to(device)
        if self.args.average_tokens_across_devices and self.args.world_size > 1:
            total = self.accelerator.gather(total).sum()
        return total

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        labels, weights = inputs.pop("labels"), inputs.pop("loss_weights")
        # Logits only from the position before the earliest labelled token: every earlier position is
        # -100 in every row, so the loss is unchanged while the vocab-sized logits shrink ~3-5x.
        keep = labels.size(1) - int(labels.ne(IGNORE).float().argmax(dim=1).min()) + 1
        outputs = model(**inputs, logits_to_keep=keep)
        total, weight_sum = weighted_token_loss(outputs.logits, labels[:, -keep:], weights[:, -keep:])
        loss = total / (num_items_in_batch if num_items_in_batch is not None else weight_sum.clamp_min(1e-8))
        if num_items_in_batch is not None and self.args.world_size > 1 and self.args.average_tokens_across_devices:
            loss = loss * self.accelerator.num_processes
        return (loss, outputs) if return_outputs else loss


class RowDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def training_arguments(cfg, output_dir):
    t = cfg["train"]
    return TrainingArguments(
        output_dir=str(output_dir), num_train_epochs=t["epochs"], max_steps=t.get("max_steps", -1),
        learning_rate=t["learning_rate"], lr_scheduler_type=t["lr_scheduler"], warmup_ratio=t["warmup_ratio"],
        weight_decay=t["weight_decay"], per_device_train_batch_size=t["batch_size"],
        per_device_eval_batch_size=t["eval_batch_size"], gradient_accumulation_steps=t["grad_accum"],
        gradient_checkpointing=t["gradient_checkpointing"], gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=cfg["model"]["dtype"] == "bfloat16", logging_steps=t["logging_steps"], eval_strategy="steps",
        eval_steps=t["eval_steps"], save_strategy="steps", save_steps=t["save_steps"],
        save_total_limit=t["save_total_limit"], dataloader_num_workers=t["num_workers"],
        remove_unused_columns=False, label_names=["labels"], report_to="none", seed=t["seed"], data_seed=t["seed"])


def build_datasets(cfg, processor):
    root = resolve(cfg["data"]["root"])
    oversample = cfg["data"]["impossible_oversample"]
    t = cfg["train"]
    train = StepDataset(frozen_steps(root, "train"), cfg["condition"], oversample, t.get("max_train_examples"))
    val = StepDataset(frozen_steps(root, "val"), cfg["condition"], 1)
    val_rows = val.rows[:: max(1, len(val.rows) // t["max_eval_examples"])][: t["max_eval_examples"]]
    encoder = VLMEncoder(processor, cfg["condition"], root, cfg["loss"]["lambda_act"], t["max_len"])
    return train.rows, val_rows, encoder


def train_sft(cfg, resume=True):
    """Train one condition; writes adapter, train_log.csv and run_summary.json under outputs/<name>/."""
    from .modeling import attach_lora, load_model, load_processor
    out = resolve(cfg["paths"]["outputs"]) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    transformers.set_seed(cfg["train"]["seed"])
    processor = load_processor(cfg, padding_side="right")
    train_rows, val_rows, encoder = build_datasets(cfg, processor)
    lengths = check_lengths(train_rows, encoder) + check_lengths(val_rows, encoder)
    model = load_model(cfg)
    model.config.use_cache = False
    model, lora_stats = attach_lora(model, cfg)
    trainer = WeightedLossTrainer(
        model=model, args=training_arguments(cfg, out / "checkpoints"), train_dataset=RowDataset(train_rows),
        eval_dataset=RowDataset(val_rows), data_collator=VLMCollator(encoder))
    checkpoints = sorted((out / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if resume and checkpoints else None)
    elapsed = time.perf_counter() - start
    final_eval = trainer.evaluate()
    trainer.save_model(str(out / "adapter"))
    import pandas as pd
    pd.DataFrame(trainer.state.log_history).to_csv(out / "train_log.csv", index=False)
    summary = {"name": cfg["name"], "condition": cfg["condition"], **lora_stats,
               "train_examples": len(train_rows), "eval_examples": len(val_rows),
               "max_sequence_length": max(lengths), "train_seconds_this_session": elapsed,
               "global_steps": trainer.state.global_step, "final_train_loss": result.training_loss,
               "final_eval_loss": final_eval.get("eval_loss"), "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
               "adapter_bytes": sum(p.stat().st_size for p in (out / "adapter").glob("adapter_model.*")),
               "data": cfg["data"], "loss": cfg["loss"], "lora": cfg["lora"], "train": cfg["train"],
               "data_sha256": json.loads((resolve(cfg["data"]["root"]) / "FROZEN.json").read_text())["splits"]}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return summary
