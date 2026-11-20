"""Single-GPU, step-level GRPO using the project's pinned Transformers/PEFT stack.

One group per optimizer update, candidates processed sequentially to bound memory.
Sampling uses the full softmax at temperature 1 so generation and objective agree.
"""
import json
import os
import random
import signal
import time
from pathlib import Path
import torch
from PIL import Image
from .config import resolve
from .data import StepDataset
from .freeze import frozen_steps, load_frozen, sha256_file
from .modeling import load_model, load_processor, attach_lora
from .prompts import build_messages
from .grpo_objective import advantages, clipped_loss
from .grpo_rewards import SimulatorReward


def completed_checkpoints(out):
    return sorted((p for p in (Path(out) / "checkpoints").glob("checkpoint-*")
                   if p.name.removeprefix("checkpoint-").isdigit() and (p / "COMPLETE").exists()),
                  key=lambda p: int(p.name.split("-")[-1]))


def completion_ids(ids, eos_ids):
    """Include the first EOS in the objective; exclude all subsequent padding."""
    for i, token in enumerate(ids.tolist()):
        if token in eos_ids:
            return ids[:i+1]
    return ids


def token_logps(model, prompt, completion):
    inputs = dict(prompt)
    inputs["input_ids"] = torch.cat([prompt["input_ids"], completion[None]], dim=1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    # Qwen caches multimodal rope deltas during generate; reset before a fresh full forward.
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "model") and hasattr(base.model, "rope_deltas"):
        base.model.rope_deltas = None
    logits = model(**inputs, use_cache=False, logits_to_keep=len(completion)+1).logits[:, :-1].float()
    return logits.log_softmax(-1).gather(-1, completion[None, :, None]).squeeze(0).squeeze(-1)


def encode_prompt(processor, row, cfg, root, device):
    messages = build_messages(row["target"], row["history"], cfg["condition"],
                              row["inventory"] if cfg["condition"] == "C" else None)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = None
    if cfg["condition"] != "C":
        with Image.open(root / row["split"] / row["image"]) as image:
            images = [image.convert("RGB")]
    return processor(text=[text], images=images, return_tensors="pt").to(device)


def checkpoint(out, step, model, processor, optimizer, sampler, counters, signature):
    target = out / "checkpoints" / f"checkpoint-{step}"
    state = {"step": step, "optimizer": optimizer.state_dict(), "sampler": sampler.getstate(),
             "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
             "counters": dict(counters), "signature": signature}
    if (target / "COMPLETE").exists():
        # Tied attempts can advance RNG/counters without advancing model weights.
        temp_state = target / "training_state.pt.tmp"
        torch.save(state, temp_state)
        os.replace(temp_state, target / "training_state.pt")
        return
    temp = target.with_name(target.name + ".incomplete")
    temp.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(temp)
    processor.save_pretrained(temp)
    torch.save(state, temp / "training_state.pt")
    (temp / "COMPLETE").write_text("complete\n")
    os.replace(temp, target)


def train_grpo(cfg, resume=True):
    if not torch.cuda.is_available():
        raise RuntimeError("GRPO requires a CUDA GPU; use reward/objective CPU tests locally")
    g = cfg["grpo"]
    if g["group_size"] < 2 or g["max_updates"] < 1 or g["max_attempts"] < 1 or g["save_steps"] < 1:
        raise ValueError("group_size >= 2; positive update/attempt/save budgets required")
    if g["learning_rate"] <= 0 or g["wall_seconds"] <= 0 or g["cache_size"] < 1:
        raise ValueError("learning_rate, wall_seconds and cache_size must be positive")
    if g["temperature"] != 1.0 or g.get("beta", 0) != 0:
        raise ValueError("This implementation uses full-softmax sampling at temperature 1 and beta=0")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Single GPU only; launch with sbatch, not torchrun")
    root, out = resolve(cfg["data"]["root"]), resolve(cfg["paths"]["outputs"]) / cfg["name"]
    rows = StepDataset(frozen_steps(root, "train"), cfg["condition"], cfg["data"]["impossible_oversample"]).rows
    frozen = load_frozen(root)
    start_adapter = g.get("init_adapter")
    if start_adapter and not (resolve(start_adapter) / "adapter_config.json").exists():
        raise FileNotFoundError(f"SFT adapter missing: {resolve(start_adapter)}")
    init_hashes = {p.name: sha256_file(p) for p in sorted(resolve(start_adapter).glob("adapter*")) if p.is_file()} if start_adapter else {}
    signature = {"condition": cfg["condition"], "model": cfg["model"], "lora": cfg["lora"], "init_adapter_sha256": init_hashes,
                 "data": frozen, "grpo": {k: v for k, v in g.items() if k not in ("max_updates", "max_attempts", "wall_seconds")}}
    previous = completed_checkpoints(out)
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError("--no-resume requires a fresh run name/output directory")
    if (out / "config.json").exists():
        old = json.loads((out / "signature.json").read_text())
        if old != signature:
            raise ValueError("Run configuration/data changed; use a new run name")
        if not previous:
            raise RuntimeError("Existing run has no complete checkpoint; choose a fresh run name")
    out.mkdir(parents=True, exist_ok=True)
    seed = g["seed"]
    sampler = random.Random(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    processor = load_processor(cfg, padding_side="left")
    adapter = str(previous[-1]) if previous else start_adapter
    if adapter:
        model = load_model(cfg, adapter=adapter, is_trainable=True)
    else:
        model, _ = attach_lora(load_model(cfg), cfg)
    # Disable stochastic dropout for comparable old/new probabilities. Switch to
    # train() only for updates so HF gradient checkpointing remains active.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    model.eval()
    model.config.use_cache = False
    if g["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable adapter parameters")
    optimizer = torch.optim.AdamW(params, lr=g["learning_rate"], weight_decay=0)
    step, counters = 0, {"attempts": 0, "tied_groups": 0, "truncated_candidates": 0}
    if previous:
        state = torch.load(previous[-1] / "training_state.pt", map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Checkpoint/config mismatch")
        optimizer.load_state_dict(state["optimizer"])
        sampler.setstate(state["sampler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        step, counters = state["step"], state["counters"]
        log = out / "groups.jsonl"
        if log.exists():
            # Discard crash-tail attempts newer than the model/optimizer snapshot.
            lines = []
            for line in log.read_text().splitlines():
                try:
                    if json.loads(line)["attempt"] <= counters["attempts"]:
                        lines.append(line)
                except json.JSONDecodeError:
                    break
            log.write_text("".join(line + "\n" for line in lines))
    (out / "signature.json").write_text(json.dumps(signature, indent=2) + "\n")
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    scorer = SimulatorReward(g["reward"], g["cache_size"])
    eos = model.generation_config.eos_token_id or processor.tokenizer.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    started, stop = time.monotonic(), [False]
    def request_stop(*_):
        stop[0] = True
    signal.signal(signal.SIGTERM, request_stop)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, request_stop)
    checkpoint(out, step, model, processor, optimizer, sampler, counters, signature)
    while step < g["max_updates"] and counters["attempts"] < g["max_attempts"]:
        if stop[0] or time.monotonic() - started >= g["wall_seconds"]:
            break
        row = sampler.choice(rows)
        prompt = encode_prompt(processor, row, cfg, root, model.device)
        width = prompt["input_ids"].shape[1]
        max_new = g["max_new_tokens"][cfg["condition"]]
        if width + max_new > g["max_length"]:
            raise ValueError("Prompt + generation budget exceeds max_length; no silent truncation")
        # Sequential draws avoid expanding B's visual batch eight-fold.
        completions, rewards, records = [], [], []
        model.eval()
        with torch.no_grad():
            for _ in range(g["group_size"]):
                generated = model.generate(**prompt, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                           repetition_penalty=1.0, max_new_tokens=max_new, use_cache=True,
                                           pad_token_id=processor.tokenizer.pad_token_id)
                ids = completion_ids(generated[0, width:].detach().clone(), eos_ids)
                truncated = int(ids[-1]) not in eos_ids
                text = processor.tokenizer.decode(ids, skip_special_tokens=True)
                record = scorer.score(row, text, cfg["condition"])
                if truncated:
                    record["components"]["truncation"] = -g["reward"]["invalid"] - record["reward"]
                    record["reward"] = -g["reward"]["invalid"]
                record.update({"truncated": truncated, "text": text})
                completions.append(ids)
                rewards.append(record["reward"])
                records.append(record)
            old_logps = [token_logps(model, prompt, ids).detach() for ids in completions]
        adv, tied = advantages(rewards)
        counters["attempts"] += 1
        counters["tied_groups"] += int(tied)
        counters["truncated_candidates"] += sum(r["truncated"] for r in records)
        losses, clips = [], []
        if not tied:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for ids, old, a in zip(completions, old_logps, adv):
                logps = token_logps(model, prompt, ids)
                loss, clip = clipped_loss(logps, old, a.to(model.device), g["clip_epsilon"])
                (loss / g["group_size"]).backward()
                losses.append(float(loss.detach()))
                clips.append(float(clip.detach()))
            norm = torch.nn.utils.clip_grad_norm_(params, g["max_grad_norm"])
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite gradient norm; checkpoint is not advanced")
            optimizer.step()
            step += 1
        with (out / "groups.jsonl").open("a") as stream:
            stream.write(json.dumps({"update": step, "attempt": counters["attempts"], "task_id": row["task_id"],
                                     "state_step": row["step"], "tied": tied, "mean_reward": sum(rewards)/len(rewards),
                                     "loss": sum(losses)/len(losses) if losses else None,
                                     "clip_fraction": sum(clips)/len(clips) if clips else None,
                                     "candidates": records}) + "\n")
        print(f"GRPO {cfg['name']} update={step} attempt={counters['attempts']} tied={tied} rewards={rewards}", flush=True)
        if not tied and step % g["save_steps"] == 0:
            checkpoint(out, step, model, processor, optimizer, sampler, counters, signature)
    checkpoint(out, step, model, processor, optimizer, sampler, counters, signature)
    model.save_pretrained(out / "adapter")
    processor.save_pretrained(out / "adapter")
    summary = {"name": cfg["name"], "condition": cfg["condition"], "updates": step, **counters,
               "status": "complete" if step >= g["max_updates"] else "attempt_budget" if counters["attempts"] >= g["max_attempts"] else "paused",
               "elapsed_seconds_this_session": time.monotonic()-started,
               "trainable_params": sum(p.numel() for p in params), "state_distribution": "frozen_train_expert_states",
               "beta": 0, "sampling_temperature": 1.0}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
