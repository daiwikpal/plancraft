"""End-to-end CPU check with a tiny random Qwen2.5-VL, the real processor and frozen data.

Covers collator -> WeightedLossTrainer step with LoRA+merger, adapter save/reload, and QwenAgent batched
generation inside run_batched. Skipped when the processor or frozen data are not available locally.
"""
import pytest

torch = pytest.importorskip("torch")
from plancraft_vlm.config import load_config, resolve  # noqa: E402

DATA = resolve("data/v1")


@pytest.fixture(scope="module")
def processor():
    if not (DATA / "FROZEN.json").exists():
        pytest.skip("frozen data not generated")
    from plancraft_vlm.modeling import load_processor
    try:
        return load_processor(load_config("sft_B.yaml"))
    except OSError:
        pytest.skip("Qwen processor not cached")


def tiny_vl():
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    torch.manual_seed(0)
    text = dict(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, max_position_embeddings=4096,
                rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]})
    vision = dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=32,
                  fullatt_block_indexes=[1], window_size=112)
    return Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig(text_config=text, vision_config=vision, **text)).float()


@pytest.mark.parametrize("condition", ["A", "B", "C"])
def test_train_step_save_reload(tmp_path, processor, condition):
    from peft import PeftModel
    from transformers import TrainingArguments
    from plancraft_vlm.collator import VLMCollator, VLMEncoder
    from plancraft_vlm.data import StepDataset
    from plancraft_vlm.freeze import frozen_steps
    from plancraft_vlm.modeling import attach_lora
    from plancraft_vlm.train import RowDataset, WeightedLossTrainer
    cfg = load_config(f"sft_{condition}.yaml")
    rows = StepDataset(frozen_steps(DATA, "train"), condition).rows[:2]
    model, _ = attach_lora(tiny_vl(), cfg)
    collator = VLMCollator(VLMEncoder(processor, condition, DATA, lambda_act=0.5))
    batch = collator(rows[:2])
    assert batch["input_ids"].shape == batch["labels"].shape == batch["loss_weights"].shape
    assert ("pixel_values" in batch) == (condition != "C")
    args = TrainingArguments(output_dir=str(tmp_path / "ckpt"), per_device_train_batch_size=1, gradient_accumulation_steps=2,
                             max_steps=1, learning_rate=1e-3, report_to="none", use_cpu=True, save_strategy="no",
                             remove_unused_columns=False, label_names=["labels"], logging_steps=1)
    trainer = WeightedLossTrainer(model=model, args=args, train_dataset=RowDataset(rows), data_collator=collator)
    trainer.train()
    assert trainer.state.log_history[0]["loss"] > 0
    trainer.save_model(str(tmp_path / "adapter"))
    reloaded = PeftModel.from_pretrained(tiny_vl(), str(tmp_path / "adapter"))
    merger = [n for n, _ in reloaded.named_parameters() if "merger" in n and "modules_to_save" in n]
    assert merger or condition == "C"


@pytest.mark.parametrize("condition", ["A", "B", "C"])
def test_qwen_agent_in_batched_runner(tmp_path, processor, condition):
    from plancraft_vlm.qwen_agent import QwenAgent
    from plancraft_vlm.runner import run_batched
    cfg = load_config(f"zeroshot_{condition}.yaml", {"eval": {"max_new_tokens": {condition: 8}}})
    agent = QwenAgent(cfg, model=tiny_vl(), processor=processor)
    summary = run_batched("test.small", tmp_path / "run", agent, condition, batch_size=2, max_steps=2, limit=3,
                          progress=False)
    assert summary["tasks"] == 3 and summary["executed_steps"] == 6 and summary["failed_tasks"] == 0
    if condition == "B":
        assert summary["reading_observations"] == 6 and summary["reading_f1"] == 0
