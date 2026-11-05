"""Metrics use impossible as the positive class; undefined means are null."""
from statistics import mean
from .data import canonical_inventory


def inventory_metrics(predicted, actual):
    p, a = canonical_inventory(predicted), canonical_inventory(actual)
    ps = {(k, v["type"], v["quantity"]) for k, v in p.items()}
    ac = {(k, v["type"], v["quantity"]) for k, v in a.items()}
    f1 = 2 * len(ps & ac) / (len(ps) + len(ac)) if ps or ac else 1.0
    return {"reading_f1": f1, "inventory_exact_match": float(p == a)}


def step_rates(episodes):
    """Fraction of executed steps the simulator rejected, and of model outputs that failed strict parsing."""
    steps = [t for e in episodes for t in e.get("trace", [])]
    parsed = [t["parse_ok"] for t in steps if t.get("parse_ok") is not None]
    valid = [t["valid"] for t in steps if t.get("valid") is not None]
    return {"executed_steps": len(steps),
            "invalid_action_rate": 1 - mean(valid) if valid else None,
            "parse_failure_rate": 1 - mean(parsed) if parsed else None}


def summarize(episodes):
    solvable = [e for e in episodes if not e["impossible"]]
    tp = sum(e["impossible"] and e["predicted_impossible"] for e in episodes)
    fp = sum(not e["impossible"] and e["predicted_impossible"] for e in episodes)
    fn = sum(e["impossible"] and not e["predicted_impossible"] for e in episodes)
    successful = [e for e in solvable if e["success"]]
    def avg(values):
        return mean(values) if values else None
    return {"tasks": len(episodes), "solvable_tasks": len(solvable),
            "solvable_success_rate": avg([int(e["success"]) for e in solvable]),
            "overall_success_rate": avg([int(e["success"]) for e in episodes]),
            "impossible_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "impossible_confusion": {"tp": tp, "fp": fp, "fn": fn},
            "extra_steps_on_success": avg([e["steps"] - e["expert_steps"] for e in successful if e.get("expert_steps") is not None]),
            "by_difficulty": {str(d): avg([int(e["success"]) for e in solvable if e["difficulty"] == d]) for d in sorted({e["difficulty"] for e in solvable}, key=str)}}
