# Reproduce the verified runs

This page preserves the original simulator-control commands. Current frozen-data/SFT/PACE setup is in `handoff_model_C.md`; GRPO and matched model evaluation are in `grpo_pace.md`. Use the pinned `train` extra for model experiments, not the early Windows dependency snapshot.

Use Python 3.11 and the setup commands in the README, then activate the environment. The package pins Plancraft 0.4.9; `requirements-lock.txt` is the full local Windows environment snapshot, including the PDF inspection utility. For other platforms prefer the project dependencies over blindly applying that platform-specific snapshot.

## Data

```powershell
plancraft-vlm generate --split train --out data/train
plancraft-vlm generate --split val --out data/val
python scripts/audit_data.py
```

The audit rewrites A/B/C exports and marks their manifest condition `ABC`; it does not modify canonical steps or screenshots. Use it only after both runs finish. Task-ID isolation does not prove semantic recipe/item disjointness; unseen-item evaluation uses explicit upstream labels.

## Controls

```powershell
plancraft-vlm evaluate --split test --baseline expert --out outputs/test-expert
plancraft-vlm evaluate --split test --baseline always-impossible --out outputs/test-impossible
plancraft-vlm evaluate --split test.small --baseline expert --out outputs/test-small-expert
plancraft-vlm evaluate --split test.small --baseline always-impossible --out outputs/test-small-impossible
python -m pytest -q
```

These commands reproduce the recorded protocol, not necessarily byte-identical action traces across platforms. The upstream planner can depend on set iteration order. Manifests record ordered task IDs, task-content SHA-256, package version, seed, resolution, action cap and elapsed time. Generation retains failed-episode screenshots if any were written, but excludes those episodes from training JSONL. Local verified runs had no failures.

Choose fresh output paths when rerunning; the CLI refuses any directory already containing a manifest. Generated images and raw traces are intentionally excluded from Git. A fresh clone must regenerate them. Test generation is available for diagnostic work but was not part of the saved train/validation data run.

## Model evaluation

Supply your own adapter or configure the included inference-server adapter:

```powershell
$env:VLM_BASE_URL = 'http://localhost:8000/v1'
$env:VLM_MODEL = 'Qwen/Qwen2.5-VL-3B-Instruct'
$env:VLM_TEMPERATURE = '0.6'
plancraft-vlm evaluate --split test.small --agent plancraft_vlm.api_agent:VLMServerAgent --condition A --seed 0 --out outputs/qwen-a-seed0
```

The server must already be running and serve that model name; this repository does not install or launch it. For B, set `VLM_READ_FIRST=1` and use `--condition B`. For C use `--condition C`; the adapter receives text state instead of an image. Repeat with five distinct seed/output pairs. The runner passes `seed + task_index` to each episode; deterministic server behavior is provider dependent.

Record model revision, server version, endpoint type, decoding settings, adapter settings and checkpoint separately alongside each model run. Current manifests do not capture these automatically. Keep API credentials outside the repository and do not publish them with run metadata.
