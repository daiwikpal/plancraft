"""WeightedLossTrainer: sum(w*CE)/sum(w) over the whole effective batch, independent of accumulation split."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM, TrainingArguments  # noqa: E402
from plancraft_vlm.train import RowDataset, WeightedLossTrainer, weighted_token_loss  # noqa: E402
from plancraft_vlm.collator import IGNORE  # noqa: E402

LAMBDA = 0.25


def tiny_model():
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                         attention_dropout=0.0, tie_word_embeddings=False)
    config._attn_implementation = "eager"
    return Qwen2ForCausalLM(config)


def examples(n=16):
    g = torch.Generator().manual_seed(1)
    rows = []
    for i in range(n):
        prompt, read, act = 3 + i % 5, i % 4, 1 + i % 3  # uneven lengths and bucket sizes
        ids = torch.randint(1, 64, (prompt + read + act,), generator=g)
        labels = torch.cat([torch.full((prompt,), IGNORE), ids[prompt:]])
        weights = torch.tensor([0.0] * prompt + [1.0] * read + [LAMBDA] * act)
        rows.append({"input_ids": ids, "labels": labels, "loss_weights": weights})
    return rows


def collate(rows):
    width = max(len(r["input_ids"]) for r in rows)

    def pad(key, value):
        return torch.stack([torch.cat([r[key], torch.full((width - len(r[key]),), value, dtype=r[key].dtype)]) for r in rows])
    return {"input_ids": pad("input_ids", 0), "labels": pad("labels", IGNORE), "loss_weights": pad("loss_weights", 0.0),
            "attention_mask": torch.stack([torch.arange(width) < len(r["input_ids"]) for r in rows]).long()}


def reference_loss(model, rows):
    total, weight = 0.0, 0.0
    with torch.no_grad():
        for r in rows:  # one row at a time: no padding involved
            t, w = weighted_token_loss(model(input_ids=r["input_ids"][None]).logits, r["labels"][None], r["loss_weights"][None])
            total, weight = total + t, weight + w
    return (total / weight).item()


def one_step(tmp_path, batch_size, accum):
    model = tiny_model()
    args = TrainingArguments(output_dir=str(tmp_path / f"b{batch_size}"), per_device_train_batch_size=batch_size,
                             gradient_accumulation_steps=accum, max_steps=1, learning_rate=0.5, optim="sgd",
                             lr_scheduler_type="constant", warmup_steps=0, weight_decay=0.0, max_grad_norm=1e9,
                             logging_steps=1, save_strategy="no", report_to="none", use_cpu=True, seed=0, data_seed=0,
                             remove_unused_columns=False, label_names=["labels"], dataloader_drop_last=False)
    trainer = WeightedLossTrainer(model=model, args=args, train_dataset=RowDataset(examples()), data_collator=collate)
    trainer.train()
    loss = next(h["loss"] for h in trainer.state.log_history if "loss" in h)
    return loss, {k: v.detach().clone() for k, v in model.named_parameters()}


def test_accumulation_split_gives_identical_loss_and_update(tmp_path):
    expected = reference_loss(tiny_model(), examples())
    loss_full, params_full = one_step(tmp_path, 16, 1)
    loss_accum, params_accum = one_step(tmp_path, 4, 4)
    assert loss_full == pytest.approx(expected, rel=1e-3)
    assert loss_accum == pytest.approx(expected, rel=1e-3)
    for name in params_full:
        torch.testing.assert_close(params_full[name], params_accum[name], rtol=1e-4, atol=1e-6)
    initial = dict(tiny_model().named_parameters())
    assert any(not torch.allclose(initial[n], params_full[n]) for n in params_full)


def test_unit_weights_equal_mean_token_cross_entropy():
    model = tiny_model()
    batch = collate(examples())
    batch["loss_weights"] = batch["labels"].ne(IGNORE).float()
    with torch.no_grad():
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        total, weight = weighted_token_loss(logits, batch["labels"], batch["loss_weights"])
        plain = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 64), batch["labels"][:, 1:].reshape(-1),
                                                  ignore_index=IGNORE)
    assert (total / weight).item() == pytest.approx(plain.item(), rel=1e-5)
