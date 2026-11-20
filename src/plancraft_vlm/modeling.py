"""Qwen2.5-VL loading and LoRA attachment shared by zero-shot eval, SFT and later GRPO."""
import os
from pathlib import Path

LANGUAGE_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
VISION_SUFFIXES = ("qkv", "proj", "gate_proj", "up_proj", "down_proj")


def torch_dtype(name):
    import torch
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def load_processor(cfg, padding_side="right"):
    from transformers import AutoProcessor
    pixels = cfg["model"]["image_pixels"]
    processor = AutoProcessor.from_pretrained(cfg["model"]["id"], min_pixels=pixels, max_pixels=pixels)
    processor.tokenizer.padding_side = padding_side
    return processor


def load_model(cfg, adapter=None, device_map="cuda", is_trainable=False):
    """Base model, optionally with a saved PEFT adapter (eval / GRPO starting point)."""
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg["model"]["id"], dtype=torch_dtype(cfg["model"]["dtype"]),
        attn_implementation=cfg["model"]["attn_implementation"], device_map=device_map)
    if adapter:
        from peft import PeftModel
        from .config import resolve
        model = PeftModel.from_pretrained(model, str(resolve(adapter)), is_trainable=is_trainable)
    return model


def lora_target_modules(model, tune_vision=False):
    """Explicit Linear names: language-model projections, plus vision-block projections if tune_vision."""
    import torch.nn as nn
    names = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if ".visual." in f".{name}":
            if tune_vision and ".blocks." in name and leaf in VISION_SUFFIXES:
                names.append(name)
        elif "language_model" in name and leaf in LANGUAGE_SUFFIXES:
            names.append(name)
    return names


def expected_trainable_params(model, targets, rank, merger_trainable):
    modules = dict(model.named_modules())
    lora = sum(rank * (modules[n].in_features + modules[n].out_features) for n in targets)
    merger = sum(p.numel() for p in model.model.visual.merger.parameters()) if merger_trainable else 0
    return lora + merger


def attach_lora(model, cfg):
    """LoRA on the language model; the vision merger is fully trained by default; vision tower optional."""
    from peft import LoraConfig, get_peft_model
    lcfg = cfg["lora"]
    targets = lora_target_modules(model, lcfg.get("tune_vision", False))
    expected = expected_trainable_params(model, targets, lcfg["r"], lcfg.get("train_merger", True))
    config = LoraConfig(r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"], bias="none",
                        target_modules=targets, modules_to_save=["merger"] if lcfg.get("train_merger", True) else None)
    peft_model = get_peft_model(model, config)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    assert trainable == expected, f"trainable params {trainable} != expected {expected}"
    return peft_model, {"trainable_params": trainable, "lora_modules": len(targets),
                        "total_params": sum(p.numel() for p in peft_model.parameters())}


def model_stats(model, model_id):
    """Base parameter count, memory footprint and cached safetensors bytes (as in HW3)."""
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(model_id, local_files_only=True))
    return {"total_params": sum(p.numel() for p in model.parameters()),
            "memory_footprint_bytes": model.get_memory_footprint(),
            "disk_bytes": sum(p.stat().st_size for p in snapshot.glob("*.safetensors")),
            "snapshot": str(snapshot), "hf_home": os.environ.get("HF_HOME")}
