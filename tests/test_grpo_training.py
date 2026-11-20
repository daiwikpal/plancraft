"""CPU probability alignment, adapter gradients and resumable state; no model download."""
import random
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
from transformers import Qwen2Config, Qwen2ForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel
from plancraft_vlm.grpo import token_logps, completion_ids, checkpoint, completed_checkpoints
from plancraft_vlm.grpo_objective import clipped_loss


def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    return Qwen2ForCausalLM(cfg)


class ProcessorStub:
    def save_pretrained(self, path):
        pass


def test_token_alignment_and_adapter_update(tmp_path):
    model = get_peft_model(tiny_model(), LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], lora_dropout=0))
    model.eval()
    prompt = {"input_ids": torch.tensor([[3, 4, 5]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
    completion = torch.tensor([6, 7, 2])
    full = torch.cat([prompt["input_ids"], completion[None]], 1)
    with torch.no_grad():
        expected = model(input_ids=full).logits[:, 2:5].log_softmax(-1).gather(-1, completion[None, :, None]).flatten()
        old = token_logps(model, prompt, completion).detach()
    assert torch.allclose(old, expected, atol=1e-6)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
    loss, _ = clipped_loss(token_logps(model, prompt, completion), old, torch.tensor(1.))
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad)
    optimizer.step()
    with torch.no_grad():
        assert token_logps(model, prompt, completion).mean() > old.mean()
    model.save_pretrained(tmp_path / "adapter")
    reloaded = PeftModel.from_pretrained(tiny_model(), tmp_path / "adapter", is_trainable=True).eval()
    assert any(p.requires_grad for p in reloaded.parameters())
    with torch.no_grad():
        assert torch.allclose(token_logps(reloaded, prompt, completion), token_logps(model, prompt, completion), atol=1e-6)


def test_checkpoint_commits_and_tied_rng_refresh(tmp_path):
    model = get_peft_model(tiny_model(), LoraConfig(r=2, target_modules=["q_proj"]))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    sampler, counters = random.Random(42), {"attempts": 1}
    checkpoint(tmp_path, 0, model, ProcessorStub(), optimizer, sampler, counters, {"run": "tiny"})
    sampler.random()
    counters["attempts"] = 2
    checkpoint(tmp_path, 0, model, ProcessorStub(), optimizer, sampler, counters, {"run": "tiny"})
    partial = tmp_path / "checkpoints" / "checkpoint-1.incomplete"
    partial.mkdir()
    (partial / "COMPLETE").touch()
    assert [p.name for p in completed_checkpoints(tmp_path)] == ["checkpoint-0"]
    state = torch.load(completed_checkpoints(tmp_path)[0] / "training_state.pt", weights_only=False)
    restored = random.Random()
    restored.setstate(state["sampler"])
    assert restored.random() == sampler.random()
    assert state["counters"]["attempts"] == 2
    assert completion_ids(torch.tensor([5, 2, 0, 0]), {2}).tolist() == [5, 2]


def test_multimodal_probability_alignment_after_generation():
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    text = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]}, eos_token_id=2, pad_token_id=0)
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=32,
                  fullatt_block_indexes=[0], window_size=56)
    cfg = Qwen2_5_VLConfig(text_config=text, vision_config=vision, image_token_id=90,
                          vision_start_token_id=91, vision_end_token_id=92, video_token_id=93)
    model = Qwen2_5_VLForConditionalGeneration(cfg).float().eval()
    prompt = {"input_ids": torch.tensor([[3, 91, 90, 92, 4]]), "attention_mask": torch.ones(1, 5, dtype=torch.long),
              "pixel_values": torch.randn(4, 3*2*14*14), "image_grid_thw": torch.tensor([[1, 2, 2]])}
    with torch.no_grad():
        generated = model.generate(**prompt, do_sample=False, max_new_tokens=2, pad_token_id=0)
        completion = generated[0, 5:]
        actual = token_logps(model, prompt, completion)
        full = dict(prompt, input_ids=torch.cat([prompt["input_ids"], completion[None]], 1),
                    attention_mask=torch.ones(1, 5+len(completion), dtype=torch.long))
        model.model.rope_deltas = None
        logits = model(**full).logits[:, 4:-1].float()
        expected = logits.log_softmax(-1).gather(-1, completion[None, :, None]).flatten()
    assert torch.allclose(actual, expected, atol=1e-6)
    loss = -token_logps(model, prompt, completion).mean()
    loss.backward()
    assert model.model.visual.patch_embed.proj.weight.grad.abs().sum() > 0
