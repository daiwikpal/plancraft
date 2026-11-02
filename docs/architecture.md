# Architecture and data contract

## Repository map

| Path | Responsibility |
|---|---|
| `src/plancraft_vlm/cli.py` | Generate/evaluate command-line entry point |
| `runner.py` | Task loading, expert plans, simulator episodes, artifacts, manifests |
| `data.py` | Canonical state, A/B/C exports, dataset wrapper, task-isolation check |
| `metrics.py` | Task success, impossible F1, efficiency, inventory comparison |
| `upstream.py` | Windows filename compatibility during upstream import |
| `api_agent.py` | User-configured inference server and strict response parsing |
| `scripts/audit_data.py` | Check train/validation IDs and screenshots; refresh exports |
| `tests/` | Data isolation, metrics, response parsing, real simulator replay |
| `results/` | Small, versioned result summaries and source-task manifests |

## Flow

Upstream split -> expert plan -> execute each action in the simulator -> record the observation immediately before that action -> retain successful episode steps -> export A/B/C from the same records. Evaluation uses the same environment and cap but delegates action selection to a control or model adapter. GUI assets are reused between tasks and inventory/episode state is reset.

## Canonical step schema, version 1

| Field | Meaning |
|---|---|
| `schema_version` | Integer, currently 1 |
| `task_id`, `split` | Original upstream identity and split |
| `step` | Zero-based action index within episode |
| `target` | Item type to craft |
| `inventory` | Object mapping numeric slot strings to `type` and integer `quantity` |
| `image` | PNG path relative to the run directory |
| `history` | At most three preceding action strings, oldest first |
| `action` | One executable expert action string |
| `impossible` | Ground-truth task label; never a visual model input |

Slot 0 is crafting output; 1-9 correspond to row-major A1-C3; 10-45 correspond to I1-I36. Empty slots are omitted. Screenshots have width 704, height 664 and three RGB channels. State snapshots are copied before subsequent simulator mutations.

`StepDataset(path, condition)` reads JSONL eagerly and returns chat examples through indexing. It does not tokenize, load images, batch, pad or mask losses. Image content parts use the project-specific `{"type":"image","path":"..."}` format; training code must convert these for its chosen processor. Assistant content is a string. Resolve paths relative to the run directory, not the working directory.

## Episode artifacts

`episodes.jsonl` retains outcome, difficulty, action count, expert reference length, stop reason and traces. `failures.jsonl` records exceptions and unsuccessful generation tasks. Evaluation `steps.jsonl` is empty because evaluation does not export supervised examples. A `complete` manifest means the loop finished; inspect failure counts to establish success. Interrupted runs have no resume support; choose a fresh directory.

## Metric definitions

Solvable success excludes impossible tasks. Overall success includes correctly identified impossible tasks. Impossible F1 uses impossible as positive: `2TP / (2TP + FP + FN)`. Extra steps averages `agent_steps - expert_steps` only over successful solvable episodes with reference lengths; the expert is a reference, not a proof of globally minimal action count. Reading F1 compares sets of exact `(slot, item, quantity)` tuples, so a wrong quantity makes that tuple incorrect. Inventory exact match requires all populated slots to match. Empty-versus-empty inventory scores 1. Undefined means and F1 denominators are JSON null.

Reading scores average reported B reconstructions across steps; missing reconstructions are omitted and coverage is reported as `reading_observations`. Task exceptions count as failures in headline success denominators. Currently exception episodes lack unseen-item metadata and are omitted from that subgroup: inspect failures before interpreting subgroup results.
