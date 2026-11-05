"""In-process Qwen2.5-VL agent with batched generation. Zero-shot = no adapter."""
import torch
from PIL import Image
from .modeling import load_model, load_processor
from .prompts import build_messages, parse_response


class QwenAgent:
    def __init__(self, cfg, adapter=None, model=None, processor=None):
        self.cfg, self.condition = cfg, cfg["condition"]
        ev = cfg["eval"]
        self.temperature, self.top_p = ev["temperature"], ev.get("top_p", 1.0)
        self.max_new_tokens = ev["max_new_tokens"][self.condition]
        self.processor = processor or load_processor(cfg, padding_side="left")
        self.processor.tokenizer.padding_side = "left"
        self.model = model or load_model(cfg, adapter=adapter if adapter is not None else cfg.get("adapter"))
        self.model.eval()

    def reset(self, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def _inputs(self, observations):
        texts, images = [], []
        for obs in observations:
            condition = "C" if "inventory" in obs else self.condition
            messages = build_messages(obs["target"], obs["history"], condition, obs.get("inventory"))
            texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            if "image" in obs:
                images.append(Image.fromarray(obs["image"]))
        batch = self.processor(text=texts, images=images or None, padding=True, return_tensors="pt")
        return batch.to(self.model.device)

    @torch.inference_mode()
    def generate(self, observations, num_return_sequences=1, max_new_tokens=None):
        """Raw completions, grouped per observation (num_return_sequences each) — also used for GRPO sampling."""
        batch = self._inputs(observations)
        sample = self.temperature > 0
        output = self.model.generate(
            **batch, do_sample=sample, temperature=self.temperature if sample else None,
            top_p=self.top_p if sample else None, top_k=None, num_return_sequences=num_return_sequences,
            max_new_tokens=max_new_tokens or self.max_new_tokens, pad_token_id=self.processor.tokenizer.pad_token_id)
        texts = self.processor.batch_decode(output[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        return [texts[i * num_return_sequences:(i + 1) * num_return_sequences] for i in range(len(observations))]

    def act_batch(self, observations):
        return [parse_response(group[0], self.condition) for group in self.generate(observations)]

    def act(self, observation):
        return self.act_batch([observation])[0]

    def sample(self, observation, n):
        return [parse_response(t, self.condition) for t in self.generate([observation], num_return_sequences=n)[0]]
