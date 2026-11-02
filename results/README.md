# Verified local runs

The machine-readable summaries and task manifests are saved in `verified_runs.json`. These are real CPU simulator runs with Plancraft 0.4.9, a 30-action cap and seed 0. Deterministic controls need no repeated seeds. Model comparisons still require the proposal's multi-seed protocol.

| Data generation | Tasks | Solvable steps | Impossible examples | Total examples | Replay failures |
|---|---:|---:|---:|---:|---:|
| Train | 1,145 | 8,014 | 200 | 8,214 | 0 |
| Validation | 570 | 3,924 | 100 | 4,024 | 0 |

All image references were checked on disk and train/validation task IDs are disjoint. Images, steps and A/B/C exports remain locally in `data/train` and `data/val`, excluded from Git. Run `scripts/audit_data.py` with the package installed to verify these and refresh exports.

| Test split | Control | Solvable success | Overall success | Impossible F1 |
|---|---|---:|---:|---:|
| Full (580) | Expert planner | 100% | 100% | 1.0000 |
| Full (580) | Always impossible | 0% | 17.24% | 0.2941 |
| Official small (117) | Expert planner | 100% | 100% | 1.0000 |
| Official small (117) | Always impossible | 0% | 17.09% | 0.2920 |

The full test contains 480 solvable and 100 impossible tasks; small contains 97 solvable and 20 impossible tasks. All 128 full-test unseen-item tasks are included in the manifests and subgroup metrics. Expert extra steps are zero by construction. These controls validate the pipeline; they provide no evidence of learned visual planning or perception accuracy. No Qwen, detector, SFT or GRPO experiment has been run.
