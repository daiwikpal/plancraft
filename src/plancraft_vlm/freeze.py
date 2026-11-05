"""Freeze generated data once: record version, counts and sha256 digests; verify them on every load."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

FROZEN = "FROZEN.json"
EXPECTED = {"train": {"tasks": 1145, "solvable_tasks": 945, "impossible_tasks": 200, "examples": 8214},
            "val": {"tasks": 570, "solvable_tasks": 470, "impossible_tasks": 100, "examples": 4024}}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_images(split_dir):
    """One digest over every PNG (relative path + bytes) in sorted order."""
    digest, count = hashlib.sha256(), 0
    for path in sorted(Path(split_dir).glob("images/**/*.png")):
        digest.update(path.relative_to(split_dir).as_posix().encode())
        digest.update(path.read_bytes())
        count += 1
    return digest.hexdigest(), count


def split_record(split_dir):
    split_dir = Path(split_dir)
    manifest = json.loads((split_dir / "manifest.json").read_text())
    if manifest.get("status") != "complete" or not manifest.get("generate"):
        raise ValueError(f"{split_dir} is not a completed generation run")
    steps = [json.loads(line) for line in (split_dir / "steps.jsonl").read_text().splitlines() if line.strip()]
    episodes = [json.loads(line) for line in (split_dir / "episodes.jsonl").read_text().splitlines() if line.strip()]
    failures = (split_dir / "failures.jsonl").read_text().strip()
    images_sha, image_count = sha256_images(split_dir)
    referenced = {r["image"] for r in steps}
    missing = [p for p in referenced if not (split_dir / p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} referenced screenshots missing, e.g. {missing[0]}")
    return {"plancraft_version": manifest["plancraft_version"], "task_sha256": manifest["task_sha256"],
            "tasks": len(episodes), "solvable_tasks": sum(not e["impossible"] for e in episodes),
            "impossible_tasks": sum(e["impossible"] for e in episodes), "examples": len(steps),
            "solvable_examples": sum(not r["impossible"] for r in steps), "failed_tasks": len(failures.splitlines()),
            "steps_sha256": sha256_file(split_dir / "steps.jsonl"), "images_sha256": images_sha,
            "image_files": image_count, "referenced_images": len(referenced)}


def freeze(root, splits=("train", "val"), reference_splits=("val", "test.small", "test"), check_expected=True):
    """Write root/FROZEN.json after validating the generated splits and caching reference plan lengths."""
    from .data import assert_disjoint
    from .runner import reference_plan_lengths
    root = Path(root)
    if (root / FROZEN).exists():
        raise FileExistsError(f"{root} is already frozen")
    records = {s: split_record(root / s) for s in splits}
    for split, record in records.items():
        if record["failed_tasks"]:
            raise ValueError(f"{split} has {record['failed_tasks']} failed expert replays")
        for key, value in (EXPECTED.get(split, {}) if check_expected else {}).items():
            if record[key] != value:
                raise ValueError(f"{split} {key} = {record[key]}, expected {value}")
    assert_disjoint([root / s / "steps.jsonl" for s in splits])
    plans_dir = root / "reference_plans"
    plans_dir.mkdir(exist_ok=True)
    plans = {}
    for split in reference_splits:
        path = plans_dir / f"{split}.json"
        path.write_text(json.dumps(reference_plan_lengths(split), indent=1) + "\n")
        plans[split] = sha256_file(path)
    frozen = {"plancraft_version": importlib.metadata.version("plancraft"), "splits": records,
              "reference_plans_sha256": plans}
    (root / FROZEN).write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


def load_frozen(root):
    path = Path(root) / FROZEN
    if not path.exists():
        raise FileNotFoundError(f"{root} is not frozen; run freeze() after generation")
    return json.loads(path.read_text())


def frozen_steps(root, split):
    """Path to a frozen split's steps.jsonl after checking its sha256 (fast; images via verify_frozen)."""
    record = load_frozen(root)["splits"][split]
    path = Path(root) / split / "steps.jsonl"
    if sha256_file(path) != record["steps_sha256"]:
        raise ValueError(f"{path} changed since freezing")
    return path


def frozen_reference_plans(root, split):
    frozen = load_frozen(root)
    path = Path(root) / "reference_plans" / f"{split}.json"
    if split not in frozen["reference_plans_sha256"] or sha256_file(path) != frozen["reference_plans_sha256"][split]:
        raise ValueError(f"reference plans for {split} are missing or changed since freezing")
    return json.loads(path.read_text())


def verify_frozen(root, images=True):
    """Re-hash steps (and optionally all screenshots) against FROZEN.json; raises on any mismatch."""
    frozen = load_frozen(root)
    for split, record in frozen["splits"].items():
        frozen_steps(root, split)
        if images and sha256_images(Path(root) / split)[0] != record["images_sha256"]:
            raise ValueError(f"{split} screenshots changed since freezing")
    for split in frozen["reference_plans_sha256"]:
        frozen_reference_plans(root, split)
    return True


def is_frozen_path(path):
    path = Path(path).resolve()
    return any((p / FROZEN).exists() for p in [path, *path.parents])
