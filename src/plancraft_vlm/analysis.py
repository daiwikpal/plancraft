"""Aggregate per-seed evaluation runs into mean +/- std tables saved under results/."""
import json
from pathlib import Path
from statistics import mean, stdev

METRICS = ["solvable_success_rate", "overall_success_rate", "impossible_f1", "extra_steps_on_success",
           "invalid_action_rate", "parse_failure_rate", "reading_f1", "inventory_exact_match"]
DIFFICULTIES = ["easy", "medium", "hard"]


def flat_summary(summary):
    row = {m: summary.get(m) for m in METRICS}
    row.update({f"sr_{d}": summary.get("by_difficulty", {}).get(d) for d in DIFFICULTIES})
    row["unseen_solvable_success_rate"] = summary.get("unseen_in_train", {}).get("solvable_success_rate")
    return row


def _stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return mean(values), (stdev(values) if len(values) > 1 else 0.0)


def aggregate_seeds(run_dirs):
    """mean/std over seeds for every headline metric; undefined metrics stay None."""
    rows = [flat_summary(json.loads((Path(d) / "summary.json").read_text())) for d in run_dirs]
    out = {"seeds": len(rows)}
    for key in rows[0]:
        out[f"{key}_mean"], out[f"{key}_std"] = _stats([r[key] for r in rows])
    return out


def results_table(result_files):
    """One row per results/<run>.json (written by evaluate.evaluate_config)."""
    import pandas as pd
    records = []
    for path in result_files:
        data = json.loads(Path(path).read_text())
        records.append({"run": data["name"], "condition": data["condition"], "split": data["split"],
                        "adapter": data.get("adapter"), **data["aggregate"]})
    return pd.DataFrame(records)


def format_mean_std(df, columns, digits=3):
    """Display helper: 'mean ± std' strings for the notebook tables."""
    shown = df[["run", "condition", "split"]].copy()
    for c in columns:
        shown[c] = [("–" if m is None or m != m else f"{m:.{digits}f} ± {s:.{digits}f}")
                    for m, s in zip(df[f"{c}_mean"], df[f"{c}_std"])]
    return shown
