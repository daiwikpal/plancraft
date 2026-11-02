# Plancraft VLM

Data and evaluation infrastructure for comparing direct visual planning (A), read-then-act with inventory reconstruction (B), and oracle-text planning (C). Uses the real Plancraft simulator and its bundled task splits. SFT model training belongs to the model workstream; GRPO is deferred.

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

Each output contains PNG screenshots, canonical step records (`steps.jsonl`), condition-specific chat examples (`sft_A/B/C.jsonl`), episode traces, failures, a summary, and a provenance manifest. Image paths are relative to that run directory. The shared `StepDataset(path, condition)` interface is framework-independent; the training collator must resolve images against `dataset.path.parent` and mask user tokens in the loss.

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

The current implementation covers data generation and evaluation. Model weights, SFT training, GRPO, and learned-model results are pending. No report sections have been drafted. Collaborator setup requires the teammate's GitHub username.

Documentation: [architecture and data contract](docs/architecture.md), [reproduction commands](docs/reproduction.md), [status and limitations](docs/status.md), [model handoff](docs/handoff.md), and [verified results](results/README.md).

Upstream: [Plancraft code and data](https://github.com/gautierdag/plancraft), pinned to PyPI `plancraft==0.4.9`. Upstream warns that older published baselines were affected by an environment bug; rerun comparisons on the same installed version. See [handoff notes](docs/handoff.md) for the implementation boundary.

Windows compatibility: the upstream tag loader splits filenames on `/`; a temporary normalization during import handles Windows separators. This project does not edit installed simulator files. `requirements-lock.txt` records the local environment; the optional PDF reader in that snapshot is needed only to inspect project reference documents.
