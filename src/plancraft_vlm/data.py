"""Common step schema and condition-specific training examples."""
import json
from pathlib import Path

ACTION_RULES = "Return one action: move: from [slot] to [slot] with quantity N; smelt: from [slot] to [slot] with quantity N; or impossible: <reason>. Slots: [0] output, [A1]-[C3] crafting, [I1]-[I36] inventory. Numeric state slot 0 is output, 1-9 are row-major A1-C3, and 10-45 are I1-I36."


def canonical_inventory(inventory):
    return {str(int(k)): {"type": v["type"], "quantity": int(v["quantity"])}
            for k, v in sorted(inventory.items(), key=lambda kv: int(kv[0])) if v["quantity"] > 0}


def format_example(row, condition):
    if condition not in ("A", "B", "C"):
        raise ValueError("condition must be A, B, or C")
    text = f"Craft: {row['target']}\nLast three actions: {json.dumps(row['history'][-3:])}\n{ACTION_RULES}"
    inventory = json.dumps(canonical_inventory(row["inventory"]), sort_keys=True)
    if condition == "C":
        text += "\nTrue inventory (numeric slot indices): " + inventory
    if condition == "B":
        text += '\nFirst write inventory as JSON with numeric slot indices, then a line Action: followed by the action.'
    content = [{"type": "text", "text": text}]
    if condition != "C":
        content.insert(0, {"type": "image", "path": row["image"]})
    answer = row["action"] if condition != "B" else inventory + "\nAction: " + row["action"]
    return {"task_id": row["task_id"], "split": row["split"], "step": row["step"],
            "messages": [{"role": "user", "content": content}, {"role": "assistant", "content": answer}]}


class StepDataset:
    def __init__(self, path, condition="A"):
        self.path = Path(path)
        self.rows = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        self.condition = condition

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return format_example(self.rows[index], self.condition)


def assert_disjoint(paths):
    seen = set()
    for path in paths:
        ids = {json.loads(line)["task_id"] for line in Path(path).read_text().splitlines() if line.strip()}
        if seen & ids:
            raise ValueError(f"Task leakage across splits: {sorted(seen & ids)[:5]}")
        seen.update(ids)
