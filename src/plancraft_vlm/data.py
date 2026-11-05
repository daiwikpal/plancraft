"""Common step schema and condition-specific training examples built at runtime from steps.jsonl."""
import json
from pathlib import Path
from .prompts import build_messages, canonical_inventory, target_text  # noqa: F401  (canonical_inventory re-exported)


def format_example(row, condition):
    """One chat example. A/B inputs never contain the true inventory; it appears only in B's target and C's input."""
    messages = build_messages(row["target"], row["history"], condition,
                              inventory=row["inventory"] if condition == "C" else None)
    messages.append({"role": "assistant", "content": [{"type": "text", "text": target_text(row, condition)}]})
    return {"task_id": row["task_id"], "split": row["split"], "step": row["step"], "condition": condition,
            "image": row["image"] if condition != "C" else None, "messages": messages}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def oversample_impossible(rows, factor):
    """Repeat impossible-task rows `factor` times (factor 1 = unchanged); shared by every condition."""
    if int(factor) != factor or factor < 1:
        raise ValueError("impossible_oversample must be a positive integer")
    return [r for r in rows for _ in range(int(factor) if r["impossible"] else 1)]


class StepDataset:
    """Rows of a canonical steps.jsonl; indexing returns raw rows (`row`) or chat examples (`__getitem__`)."""

    def __init__(self, path, condition="A", impossible_oversample=1, limit=None):
        self.path = Path(path)
        self.rows = oversample_impossible(read_jsonl(self.path), impossible_oversample)
        if limit:
            self.rows = self.rows[:limit]
        self.condition = condition

    @property
    def image_root(self):
        return self.path.parent

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return format_example(self.rows[index], self.condition)


def assert_disjoint(paths):
    seen = set()
    for path in paths:
        ids = {row["task_id"] for row in read_jsonl(path)}
        if seen & ids:
            raise ValueError(f"Task leakage across splits: {sorted(seen & ids)[:5]}")
        seen.update(ids)
