"""Replay real upstream tasks; never fabricate observations or successful outcomes."""
import copy
import hashlib
import importlib.metadata
import importlib
import json
import random
import time
from pathlib import Path
from PIL import Image
from .upstream import load
from .data import canonical_inventory, format_example
from .metrics import summarize, inventory_metrics

PlancraftGymWrapper, get_plancraft_examples, get_subplans = load()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def run(split, out, limit=None, max_steps=30, seed=0, baseline="expert", generate=False, agent=None, condition="A"):
    if max_steps < 1 or (limit is not None and limit < 1):
        raise ValueError("max_steps and limit must be positive")
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    if manifest.exists():
        raise FileExistsError(f"Choose a new output directory: {root}")
    examples = get_plancraft_examples(split)
    if limit:
        examples = examples[:limit]
    random.seed(seed)
    episodes, rows, failures = [], [], []
    start = time.time()
    policy = None
    if agent:
        module, name = agent.split(":", 1)
        policy = getattr(importlib.import_module(module), name)()
    write_json(manifest, {"status": "running", "split": split, "seed": seed, "baseline": agent or baseline,
                          "max_steps": max_steps, "generate": generate, "condition": "ABC" if generate else condition})
    env = None
    for index, example in enumerate(examples):
        task_id = str(example.id)
        history, pending_rows, trace = [], [], []
        try:
            if policy:
                policy.reset(seed=seed + index)
            if env is None:
                env = PlancraftGymWrapper(example, max_steps=max_steps, resolution="high", use_text_inventory=False)
            else:
                env.example = example
                env.current_step, env.stopped, env.success = 0, False, False
                env.environment.reset(copy.deepcopy(example.slotted_inventory))
            obs, *_ = env.step()
            subplans, _ = get_subplans(copy.deepcopy(obs))
            plan = [a for subplan in subplans for a in subplan]
            success, predicted_impossible, reason = False, False, "max_steps_reached"
            for step in range(max_steps):
                reading = None
                if policy:
                    # Only the selected observation is exposed to the model adapter.
                    model_input = {"target": example.target, "history": history[-3:]}
                    if condition == "C":
                        model_input["inventory"] = canonical_inventory(copy.deepcopy(obs["inventory"]))
                    else:
                        model_input["image"] = obs["image"].copy()
                    response = policy.act(model_input)
                    action = response["action"]
                    if condition == "B" and response.get("inventory") is not None:
                        reading = inventory_metrics(response["inventory"], obs["inventory"])
                elif baseline == "expert":
                    if step >= len(plan):
                        reason = "expert_plan_exhausted"
                        break
                    action = plan[step]
                elif baseline == "always-impossible":
                    action = "impossible: control always declares impossible"
                else:
                    raise ValueError(f"Unknown baseline: {baseline}")
                state = canonical_inventory(copy.deepcopy(obs["inventory"]))
                image_path = f"images/{index:05d}/{step:03d}.png"
                if generate:
                    path = root / image_path
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(obs["image"]).save(path)
                row = {"schema_version": 1, "task_id": task_id, "split": split, "step": step,
                       "target": example.target, "inventory": state, "image": image_path,
                       "history": history[-3:], "action": action, "impossible": example.impossible}
                pending_rows.append(row)
                obs, reward, terminated, truncated, info = env.step(action)
                history.append(action)
                predicted_impossible = info.get("reason") in ("correctly_identified_impossible", "incorrect_stop")
                trace.append({"step": step, "inventory": state, "action": action, "info": info, "reading": reading})
                if terminated or truncated:
                    success = bool(reward)
                    reason = info.get("reason", "terminated")
                    break
            episode = {"task_id": task_id, "impossible": example.impossible, "difficulty": str(example.complexity_split), "unseen_in_train": example.unseen_in_train,
                       "success": success, "predicted_impossible": predicted_impossible, "steps": len(history),
                       "expert_steps": None if example.impossible else len(plan), "reason": reason, "trace": trace}
            episodes.append(episode)
            if generate and success:
                rows.extend(pending_rows)
            elif generate:
                failures.append({"task_id": task_id, "error": reason})
        except Exception as exc:
            failures.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})
            episodes.append({"task_id": task_id, "impossible": example.impossible, "difficulty": str(example.complexity_split),
                             "success": False, "predicted_impossible": False, "steps": len(history),
                             "expert_steps": None, "reason": "execution_error"})
        if (index + 1) % 100 == 0:
            print(f"{split}: {index+1}/{len(examples)} tasks", flush=True)
    for name, records in [("episodes", episodes), ("failures", failures), ("steps", rows)]:
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    if generate:
        for export_condition in "ABC":
            (root / f"sft_{export_condition}.jsonl").write_text("".join(json.dumps(format_example(r, export_condition)) + "\n" for r in rows), encoding="utf-8")
    summary = summarize(episodes)
    unseen = [e for e in episodes if e.get("unseen_in_train")]
    summary["unseen_in_train"] = summarize(unseen)
    readings = [t["reading"] for e in episodes for t in e.get("trace", []) if t.get("reading") is not None]
    summary["reading_observations"] = len(readings)
    for metric in ("reading_f1", "inventory_exact_match"):
        summary[metric] = sum(r[metric] for r in readings) / len(readings) if readings else None
    summary.update({"step_examples": len(rows), "failed_tasks": len(failures)})
    write_json(root / "summary.json", summary)
    task_digest = hashlib.sha256(json.dumps([e.model_dump(mode="json") for e in examples], sort_keys=True).encode()).hexdigest()
    write_json(manifest, {"status": "complete", "plancraft_version": importlib.metadata.version("plancraft"),
                          "split": split, "task_sha256": task_digest, "task_ids": [str(e.id) for e in examples],
                          "seed": seed, "baseline": agent or baseline, "condition": "ABC" if generate else condition, "max_steps": max_steps, "resolution": "high",
                          "elapsed_seconds": time.time() - start, "generate": generate})
    return summary

