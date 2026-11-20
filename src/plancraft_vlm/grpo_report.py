"""Summarize GRPO group logs without loading a model or GPU libraries."""
import json
from pathlib import Path
from statistics import mean


def summarize_grpo(run):
    root = Path(run)
    groups = [json.loads(line) for line in (root / "groups.jsonl").read_text().splitlines() if line.strip()]
    candidates = [c for g in groups for c in g["candidates"]]
    def avg(values):
        return mean(values) if values else None
    summary = {"groups": len(groups), "candidates": len(candidates),
               "tied_group_rate": avg([int(g["tied"]) for g in groups]),
               "mean_candidate_reward": avg([c["reward"] for c in candidates]),
               "parse_failure_rate": avg([int(not c["parse_ok"]) for c in candidates]),
               "invalid_rate": avg([int(not c["valid"]) for c in candidates]),
               "truncation_rate": avg([int(c["truncated"]) for c in candidates]),
               "unknown_distance_rate": avg([int(c["distance_unknown"]) for c in candidates]),
               "positive_progress_rate": avg([int(c["progress"] > 0) for c in candidates]),
               "candidate_goal_rate": avg([int(c["success"]) for c in candidates]),
               "reading_f1": avg([c["reading_f1"] for c in candidates]),
               "reward_components": {k: avg([c["components"].get(k, 0) for c in candidates])
                                     for k in sorted({k for c in candidates for k in c["components"]})},
               "interpretation": "Training candidate diagnostics, not closed-loop task success."}
    (root / "grpo_diagnostics.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
