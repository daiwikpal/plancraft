"""Evaluate one config (zero-shot or SFT adapter) over seeds; resumable per seed; writes results/<run>.json."""
import json
from .analysis import aggregate_seeds
from .config import resolve
from .freeze import frozen_reference_plans


def eval_dir(cfg, split, seed, tag=None):
    name = cfg["name"] + (f"_{tag}" if tag else "")
    return resolve(cfg["paths"]["outputs"]) / "eval" / name / split / f"seed{seed}"


def val_subset(cfg, n_tasks):
    """Deterministic strided subset of val task ids (covers the whole split, impossible tasks included)."""
    ids = sorted(frozen_reference_plans(resolve(cfg["data"]["root"]), "val"))
    return ids[:: max(1, len(ids) // n_tasks)][:n_tasks]


def checkpoint_candidates(cfg):
    run = resolve(cfg["paths"]["outputs"]) / cfg["name"]
    checkpoints = sorted((p for p in (run / "checkpoints").glob("checkpoint-*")
                          if p.name.removeprefix("checkpoint-").isdigit() and (p / "adapter_config.json").exists()
                          and (not (p / "training_state.pt").exists() or (p / "COMPLETE").exists())),
                         key=lambda p: int(p.name.split("-")[1]))
    return [*checkpoints, run / "adapter"]


def select_checkpoint(cfg, n_tasks=None, seed=0):
    """Pick the adapter with the best val overall success (solvable SR, then later step, break ties)."""
    n_tasks = n_tasks or cfg["eval"]["select_val_tasks"]
    ids, scores = val_subset(cfg, n_tasks), []
    for order, candidate in enumerate(checkpoint_candidates(cfg)):
        agg = evaluate_config(cfg, split="val", seeds=[seed], adapter=str(candidate), tag=f"select-{candidate.name}",
                              task_ids=ids)["aggregate"]
        scores.append({"adapter": str(candidate), "overall": agg["overall_success_rate_mean"],
                       "solvable": agg["solvable_success_rate_mean"], "order": order})
    best = max(scores, key=lambda s: (s["overall"] or 0, s["solvable"] or 0, s["order"]))
    results = resolve(cfg["paths"]["results"])
    results.mkdir(parents=True, exist_ok=True)
    (results / f"{cfg['name']}_selection.json").write_text(
        json.dumps({"val_tasks": ids, "seed": seed, "scores": scores, "best": best["adapter"]}, indent=2) + "\n")
    return best["adapter"]


def evaluate_config(cfg, split=None, seeds=None, limit=None, adapter=None, tag=None, agent=None, task_ids=None):
    """Run every missing seed, then aggregate all seeds. `adapter` overrides cfg (checkpoint selection)."""
    from .qwen_agent import QwenAgent
    from .runner import run_batched
    ev = cfg["eval"]
    split, seeds = split or ev["split"], seeds if seeds is not None else ev["seeds"]
    limit = limit if limit is not None else ev.get("limit")
    adapter = adapter if adapter is not None else cfg.get("adapter")
    plans = frozen_reference_plans(resolve(cfg["data"]["root"]), split)
    dirs = []
    for seed in seeds:
        out = eval_dir(cfg, split, seed, tag)
        dirs.append(out)
        if (out / "summary.json").exists():
            continue
        if (out / "manifest.json").exists():
            (out / "manifest.json").unlink()  # interrupted run of this seed: start it again from scratch
        agent = agent or QwenAgent(cfg, adapter=adapter)
        run_batched(split, out, agent, cfg["condition"], seed=seed, max_steps=ev["max_steps"],
                    batch_size=ev["batch_size"], limit=limit, task_ids=task_ids, reference_plans=plans,
                    manifest_extra={"run": cfg["name"], "model": cfg["model"]["id"], "adapter": adapter,
                                    "temperature": ev["temperature"], "top_p": ev.get("top_p", 1.0),
                                    "max_new_tokens": ev["max_new_tokens"][cfg["condition"]]})
    # Seeds may run as parallel jobs: aggregate every finished seed of this config, not just the ones run here.
    done = [d for d in (eval_dir(cfg, split, s, tag) for s in sorted(set(ev["seeds"]) | set(seeds))) if (d / "summary.json").exists()]
    result = {"name": cfg["name"] + (f"_{tag}" if tag else ""), "condition": cfg["condition"], "split": split,
              "adapter": adapter, "limit": limit, "task_ids": task_ids, "seeds": [int(d.name[4:]) for d in done],
              "run_dirs": [str(d) for d in done], "aggregate": aggregate_seeds(done)}
    results = resolve(cfg["paths"]["results"])
    results.mkdir(parents=True, exist_ok=True)
    (results / f"{result['name']}_{split}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
