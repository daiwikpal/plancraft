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
from .data import canonical_inventory
from .metrics import summarize, inventory_metrics, step_rates

PlancraftGymWrapper, get_plancraft_examples, get_subplans = load()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, records):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def task_digest(examples):
    return hashlib.sha256(json.dumps([e.model_dump(mode="json") for e in examples], sort_keys=True).encode()).hexdigest()


def reset_env(env, example, max_steps):
    """Reuse GUI assets across tasks; examples are deep-copied so the simulator never mutates task data."""
    if env is None:
        env = PlancraftGymWrapper(copy.deepcopy(example), max_steps=max_steps, resolution="high", use_text_inventory=False)
    else:
        env.example = example
        env.current_step, env.stopped, env.success = 0, False, False
        env.environment.reset(copy.deepcopy(example.slotted_inventory))
    obs, *_ = env.step()
    return env, obs


def expert_plan(obs):
    subplans, _ = get_subplans(copy.deepcopy(obs))
    return [a for subplan in subplans for a in subplan]


def reference_plan_lengths(split, examples=None):
    """Expert action count per solvable task (None for impossible tasks); computed once and frozen."""
    examples = examples if examples is not None else get_plancraft_examples(split)
    lengths, env = {}, None
    for example in examples:
        if example.impossible:
            lengths[str(example.id)] = None
            continue
        env, obs = reset_env(env, example, 30)
        lengths[str(example.id)] = len(expert_plan(obs))
    return lengths


def episode_record(example, success, predicted_impossible, steps, expert_steps, reason, trace):
    return {"task_id": str(example.id), "impossible": example.impossible, "difficulty": str(example.complexity_split),
            "unseen_in_train": example.unseen_in_train, "success": success, "predicted_impossible": predicted_impossible,
            "steps": steps, "expert_steps": None if example.impossible else expert_steps, "reason": reason, "trace": trace}


def env_step(env, action):
    """Execute one action string; also report whether the simulator accepted it as a valid action."""
    valid = not isinstance(env.parse_raw_model_response(action), str)
    obs, reward, terminated, truncated, info = env.step(action)
    return obs, reward, terminated, truncated, info, valid


def model_input(example, obs, history, condition):
    # Only the selected observation is exposed to the model adapter.
    item = {"target": example.target, "history": history[-3:]}
    if condition == "C":
        item["inventory"] = canonical_inventory(copy.deepcopy(obs["inventory"]))
    else:
        item["image"] = obs["image"].copy()
    return item


def reading_record(response, obs):
    """B reading vs the true inventory; a missing or unparseable reading scores 0, never omitted."""
    if response.get("inventory") is None:
        return {"reading_f1": 0.0, "inventory_exact_match": 0.0, "missing": True}
    return {**inventory_metrics(response["inventory"], obs["inventory"]), "missing": False}


def finalize(root, split, examples, episodes, failures, rows, manifest_extra, start, generate=False):
    write_jsonl(root / "episodes.jsonl", episodes)
    write_jsonl(root / "failures.jsonl", failures)
    write_jsonl(root / "steps.jsonl", rows)
    summary = summarize(episodes)
    summary["unseen_in_train"] = summarize([e for e in episodes if e.get("unseen_in_train")])
    readings = [t["reading"] for e in episodes for t in e.get("trace", []) if t.get("reading") is not None]
    summary["reading_observations"] = len(readings)
    summary["reading_missing"] = sum(r.get("missing", False) for r in readings)
    for metric in ("reading_f1", "inventory_exact_match"):
        summary[metric] = sum(r[metric] for r in readings) / len(readings) if readings else None
    summary.update(step_rates(episodes))
    summary.update({"step_examples": len(rows), "failed_tasks": len(failures)})
    write_json(root / "summary.json", summary)
    write_json(root / "manifest.json", {"status": "complete", "plancraft_version": importlib.metadata.version("plancraft"),
                                        "split": split, "task_sha256": task_digest(examples),
                                        "task_ids": [str(e.id) for e in examples], "resolution": "high",
                                        "elapsed_seconds": time.time() - start, "generate": generate, **manifest_extra})
    return summary


def prepare_output(out, generate):
    from .freeze import is_frozen_path
    root = Path(out)
    if generate and is_frozen_path(root):
        raise FileExistsError(f"{root} is inside frozen data; generate into a new version directory")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        raise FileExistsError(f"Choose a new output directory: {root}")
    return root


def run(split, out, limit=None, max_steps=30, seed=0, baseline="expert", generate=False, agent=None, condition="A"):
    """Sequential runner: expert data generation, simulator controls, or a single-observation agent."""
    if max_steps < 1 or (limit is not None and limit < 1):
        raise ValueError("max_steps and limit must be positive")
    root = prepare_output(out, generate)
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
    extra = {"seed": seed, "baseline": agent or baseline, "max_steps": max_steps,
             "condition": "ABC" if generate else condition}
    write_json(root / "manifest.json", {"status": "running", "split": split, "generate": generate, **extra})
    env = None
    for index, example in enumerate(examples):
        history, pending_rows, trace = [], [], []
        try:
            if policy:
                policy.reset(seed=seed + index)
            env, obs = reset_env(env, example, max_steps)
            plan = expert_plan(obs)
            success, predicted_impossible, reason = False, False, "max_steps_reached"
            for step in range(max_steps):
                reading, response = None, None
                if policy:
                    response = policy.act(model_input(example, obs, history, condition))
                    action = response["action"]
                    if condition == "B":
                        reading = reading_record(response, obs)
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
                pending_rows.append({"schema_version": 1, "task_id": str(example.id), "split": split, "step": step,
                                     "target": example.target, "inventory": state, "image": image_path,
                                     "history": history[-3:], "action": action, "impossible": example.impossible})
                obs, reward, terminated, truncated, info, valid = env_step(env, action)
                history.append(action)
                predicted_impossible = info.get("reason") in ("correctly_identified_impossible", "incorrect_stop")
                trace.append({"step": step, "inventory": state, "action": action, "valid": valid, "info": info,
                              "reading": reading, "raw": response.get("raw") if response else None,
                              "parse_ok": response.get("parse_ok") if response else None})
                if terminated or truncated:
                    success, reason = bool(reward), info.get("reason", "terminated")
                    break
            episodes.append(episode_record(example, success, predicted_impossible, len(history), len(plan), reason, trace))
            if generate and success:
                rows.extend(pending_rows)
            elif generate:
                failures.append({"task_id": str(example.id), "error": reason})
        except Exception as exc:
            failures.append({"task_id": str(example.id), "error": f"{type(exc).__name__}: {exc}"})
            episodes.append(episode_record(example, False, False, len(history), None, "execution_error", trace))
        if (index + 1) % 100 == 0:
            print(f"{split}: {index+1}/{len(examples)} tasks", flush=True)
    return finalize(root, split, examples, episodes, failures, rows, extra, start, generate)


def run_batched(split, out, agent, condition, seed=0, max_steps=30, batch_size=16, limit=None, task_ids=None,
                reference_plans=None, manifest_extra=None, progress=True):
    """Lockstep evaluation: a pool of environments advances together and one batched model call serves them all.

    `agent.act_batch(list_of_inputs) -> list_of_responses`; seeding is per run (agent.reset(seed) once).
    """
    if condition not in ("A", "B", "C"):
        raise ValueError("condition must be A, B or C")
    root = prepare_output(out, generate=False)
    examples = get_plancraft_examples(split)
    if task_ids is not None:
        wanted = set(map(str, task_ids))
        examples = [e for e in examples if str(e.id) in wanted]
    if limit:
        examples = examples[:limit]
    plans = reference_plans if reference_plans is not None else reference_plan_lengths(split, examples)
    random.seed(seed)
    agent.reset(seed=seed)
    extra = {"seed": seed, "condition": condition, "max_steps": max_steps, "batch_size": batch_size,
             "seeding": "per-run", **(manifest_extra or {})}
    write_json(root / "manifest.json", {"status": "running", "split": split, **extra})
    start = time.time()
    queue = list(enumerate(examples))[::-1]
    envs, slots, episodes, failures = [None] * batch_size, {}, {}, []

    def fill(slot):
        while queue:
            index, example = queue.pop()
            try:
                envs[slot], obs = reset_env(envs[slot], example, max_steps)
                slots[slot] = {"index": index, "example": example, "obs": obs, "history": [], "trace": []}
                return
            except Exception as exc:
                failures.append({"task_id": str(example.id), "error": f"{type(exc).__name__}: {exc}"})
                episodes[index] = episode_record(example, False, False, 0, plans.get(str(example.id)), "execution_error", [])
        slots.pop(slot, None)

    def finish(slot, success, predicted_impossible, reason):
        s = slots[slot]
        episodes[s["index"]] = episode_record(s["example"], success, predicted_impossible, len(s["history"]),
                                              plans.get(str(s["example"].id)), reason, s["trace"])
        if progress and len(episodes) % 25 == 0:
            print(f"{split} seed {seed}: {len(episodes)}/{len(examples)} episodes, {time.time() - start:.0f}s", flush=True)
        fill(slot)

    for slot in range(min(batch_size, len(examples))):
        fill(slot)
    while slots:
        active = sorted(slots)
        responses = agent.act_batch([model_input(slots[i]["example"], slots[i]["obs"], slots[i]["history"], condition)
                                     for i in active])
        for slot, response in zip(active, responses):
            s = slots[slot]
            try:
                state = canonical_inventory(copy.deepcopy(s["obs"]["inventory"]))
                reading = reading_record(response, s["obs"]) if condition == "B" else None
                action = response["action"]
                obs, reward, terminated, truncated, info, valid = env_step(envs[slot], action)
                s["history"].append(action)
                s["trace"].append({"step": len(s["trace"]), "inventory": state, "action": action, "valid": valid,
                                   "info": info, "reading": reading, "raw": response.get("raw"),
                                   "parse_ok": response.get("parse_ok"),
                                   "predicted_inventory": response.get("inventory") if condition == "B" else None})
                predicted_impossible = info.get("reason") in ("correctly_identified_impossible", "incorrect_stop")
                if terminated or truncated:
                    finish(slot, bool(reward), predicted_impossible, info.get("reason", "terminated"))
                elif len(s["history"]) >= max_steps:
                    finish(slot, False, False, "max_steps_reached")
                else:
                    s["obs"] = obs
            except Exception as exc:
                failures.append({"task_id": str(s["example"].id), "error": f"{type(exc).__name__}: {exc}"})
                finish(slot, False, False, "execution_error")
    ordered = [episodes[i] for i in sorted(episodes)]
    return finalize(root, split, examples, ordered, failures, [], extra, start)
