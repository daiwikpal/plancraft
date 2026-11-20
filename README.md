# Plancraft VLM

Qwen2.5-VL planning experiments for Plancraft: direct screenshot-to-action (A), read-then-act inventory reconstruction (B), and oracle-text planning (C). Includes frozen expert data, LoRA SFT, single-step simulator-reward GRPO, and shared batched evaluation on PACE.

## PACE training and final experiments

Use the existing PACE environment and checkpoints. See [GRPO commands and algorithm](docs/grpo_pace.md), [final experiment plan](docs/final_project_plan.md), and [Model C/SFT setup](docs/handoff_model_C.md).

```bash
mkdir -p logs
# First run the update smoke and saved-adapter reload described in the runbook:
sbatch scripts/slurm/grpo.sbatch configs/grpo_C.yaml --smoke
# After each condition's smoke passes:
bash scripts/slurm/submit_grpo.sh A B C
plancraft-vlm grpo-report --run outputs/grpo_C
```

The A/B/C GRPO configs initialize from their corresponding PACE SFT adapters. Checkpoint path overrides, resume, validation selection, full-test evaluation, reward ablations and the zero-shot initialization control are documented in the runbook. Local CPU tests cover rewards, objectives and tiny-model adapter updates; a full Qwen GPU run must be verified on PACE before reporting GRPO results.

## Setup

Python 3.11 or newer. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pytest -q
```

## Generate expert demonstrations

```powershell
plancraft-vlm generate --split train --out data/train
plancraft-vlm generate --split val --out data/val
plancraft-vlm generate --split test --out data/test
```

Use the executable in `.venv/Scripts` if the environment is not activated. For a small smoke test add `--limit 3` and use a fresh output directory. Existing completed or interrupted run directories are protected from overwrite. Test demonstrations are for diagnostics only, never training or model selection.

Each output contains PNG screenshots, canonical step records (`steps.jsonl`), condition-specific chat examples (`sft_A/B/C.jsonl`), episode traces, failures, a summary, and a provenance manifest. Image paths are relative to that run directory. The shared `StepDataset` exposes raw rows and chat examples; the implemented `VLMEncoder`/`VLMCollator` handles the Qwen processor and assistant-only weighted loss masks. Model training reads frozen `data/v1` steps and formats examples at runtime.

Every example includes task ID, original split, target, true inventory, preceding three actions, and one expert action. The true inventory appears only in B's supervised answer and C's input. A/B inputs contain no oracle inventory. Only successful expert episodes enter the training files, including correctly identified impossible tasks. Generation preserves upstream splits, and `assert_disjoint` checks task IDs across generated step files. Counts are measured rather than assumed from the proposal.

## Evaluate

```powershell
plancraft-vlm evaluate --split test --baseline expert --out outputs/test-expert
plancraft-vlm evaluate --split test --baseline always-impossible --out outputs/test-impossible
```

These are an oracle sanity control and a trivial classification control. They are not Qwen or trained VLM baselines. A 30-action cap is enforced by the runner, including invalid attempts. All tasks, including execution errors, remain in evaluation denominators. `--limit` selects a prefix for debugging, not a representative benchmark subset.

For learned models supply `--agent your_module:YourAgent --condition A` (or B/C). The adapter implements `reset(seed=...)` per episode and `act(observation) -> {"action": str, "inventory": optional_dict}`. Inputs contain target and three-action history, plus an RGB NumPy image for A/B or canonical inventory for C. B should return its reconstructed inventory as numeric-slot JSON. No task labels, expert plan, or ground-truth state enter visual adapters. The evaluator computes reference plans separately for efficiency measurements. Agent code owns model loading, generation temperature, and parsing its output into one action.

Metrics include solvable-task success, overall success, impossible-positive F1/confusion counts, success by difficulty, and mean extra steps relative to the expert on successful solvable tasks. B additionally reports mean step-level F1 over `(slot, item, quantity)` tuples and exact inventory match. Undefined metrics are `null`. Traces retain ground truth for offline failure analysis; perception causality is not inferred automatically.

An inference-server adapter is included as `plancraft_vlm.api_agent:VLMServerAgent`. Set `VLM_BASE_URL` and `VLM_MODEL` to your Qwen-compatible server; optionally set `VLM_API_KEY`, `VLM_TEMPERATURE` (default 0.6), and `VLM_READ_FIRST=1` for B. Then evaluate with `--agent plancraft_vlm.api_agent:VLMServerAgent --condition B`. This sends screenshots to the configured endpoint and may use paid inference if you configure a paid server. No inference calls have been made during setup. Strict JSON reconstruction parsing failures count as episode errors.

For the proposal protocol, run model evaluations across five seeds at temperature 0.6 in the adapter. Use `--split test.small` for the bundled 117-task subset and `--split test` for all 580 test tasks. The installed data explicitly labels 128 test tasks `unseen_in_train`; the evaluator reports that subgroup separately. Do not substitute an arbitrary prefix for the official subset.

## Scope and sources

The repository includes SFT and GRPO training code. SFT runs/checkpoints live on PACE; the milestone reports their outcomes. GRPO code does not imply completed GRPO experiments. See the status page for implementation evidence and remaining GPU verification.

Documentation: [architecture and data contract](docs/architecture.md), [reproduction commands](docs/reproduction.md), [status and limitations](docs/status.md), [model handoff](docs/handoff.md), and [verified results](results/README.md).

Upstream: [Plancraft code and data](https://github.com/gautierdag/plancraft), pinned to PyPI `plancraft==0.4.9`. Upstream warns that older published baselines were affected by an environment bug; rerun comparisons on the same installed version. See [handoff notes](docs/handoff.md) for the implementation boundary.

Windows compatibility: the upstream tag loader splits filenames on `/`; a temporary normalization during import handles Windows separators. This project does not edit installed simulator files. `requirements-lock.txt` records the local environment; the optional PDF reader in that snapshot is needed only to inspect project reference documents.
