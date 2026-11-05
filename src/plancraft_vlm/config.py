"""YAML run configs: configs/base.yaml deep-merged with one run file. Runs may not override `data`."""
import copy
from pathlib import Path
import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / "configs"


def deep_merge(base, override):
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        merged[key] = deep_merge(merged[key], value) if isinstance(value, dict) and isinstance(merged.get(key), dict) else value
    return merged


def load_config(path, overrides=None):
    """Load a run config; `overrides` (dict) is for notebook/CLI tweaks such as smoke mode."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = CONFIG_DIR / path
    run = yaml.safe_load(path.read_text()) or {}
    if "data" in run or "data" in (overrides or {}):
        raise ValueError("`data` is frozen in base.yaml so every condition sees the same examples")
    base = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text())
    cfg = deep_merge(deep_merge(base, run), overrides)
    if cfg.get("condition") not in ("A", "B", "C"):
        raise ValueError("config must set condition: A, B or C")
    if cfg.get("smoke"):
        cfg = deep_merge(cfg, cfg.get("smoke_overrides", {}))
        cfg["name"] = cfg["name"] + "_smoke"
    cfg["config_path"] = str(path)
    return cfg


def resolve(path):
    """Resolve repo-relative paths in configs independently of the notebook's working directory."""
    path = Path(path)
    return path if path.is_absolute() else REPO / path
