"""LoRA targets only language-model projections, merger fully trainable; tiny random Qwen2.5-VL on CPU."""
import pytest

torch = pytest.importorskip("torch")
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration  # noqa: E402
from plancraft_vlm.modeling import attach_lora, lora_target_modules  # noqa: E402

CFG = {"lora": {"r": 4, "alpha": 8, "dropout": 0.0, "train_merger": True, "tune_vision": False}}


def tiny_vl():
    text = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, max_position_embeddings=64, rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]})
    vision = dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=32,
                  fullatt_block_indexes=[1], window_size=56)
    return Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig(text_config=text, vision_config=vision, **text))


def test_targets_exclude_vision_unless_requested():
    model = tiny_vl()
    language = lora_target_modules(model)
    assert language and all("visual" not in n and "language_model" in n for n in language)
    assert len(language) == 2 * 7
    with_vision = lora_target_modules(model, tune_vision=True)
    assert set(language) < set(with_vision) and any(".visual.blocks." in n for n in with_vision)
    assert not any("merger" in n for n in with_vision)


def test_merger_fully_trainable_and_count_asserted():
    model, stats = attach_lora(tiny_vl(), CFG)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any("merger" in n and "modules_to_save" in n for n in trainable)
    assert not any("visual.blocks" in n for n in trainable)
    assert stats["trainable_params"] == sum(p.numel() for n, p in model.named_parameters() if p.requires_grad)
