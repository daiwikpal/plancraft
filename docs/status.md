# Implementation status

## Verified

Real expert generation succeeded for all 1,145 train and 570 validation tasks. Training contains 8,014 solvable steps plus 200 impossible examples; validation contains 3,924 solvable steps plus 100 impossible examples. A/B/C share frozen states and task IDs. The repository includes weighted-loss SFT, saved merger/LoRA adapters, checkpoint selection, batched Qwen evaluation and seed aggregation. SFT models were trained/evaluated on PACE as described in the milestone; those adapters and raw outputs need not live in Git.

Expert and always-impossible controls were evaluated on the complete 580-task test set and official 117-task subset. See `results/README.md` and `results/verified_runs.json` for measured outcomes. These are simulator sanity controls, not learned-model baselines.

The GRPO implementation now includes A/B/C configs, exact-token group sampling/objective, independent simulator replay, progress/impossibility/reading rewards, bounded planner cache, trainable SFT adapter reload, optimizer/RNG resume, PACE signal handling, and training diagnostics. Tiny CPU tests check probability alignment, gradient direction, adapter save/reload and checkpoint state; real simulator tests check candidate isolation, no-op penalties and output-slot bookkeeping. Full Qwen CUDA/multimodal training and real PACE scheduling still require the documented GPU smoke runs. No GRPO performance result is claimed.

Use `docs/grpo_pace.md` for execution and `docs/final_project_plan.md` for the remaining experiments and final delivery. Old `results/headline_table.csv` contains pending SFT rows; regenerate it from the actual PACE result files before using it in the final report.

## Pending work and dependencies

| Work | Dependency / limitation |
|---|---|
| Existing SFT/zero-shot results | Preserve PACE run configs, checkpoint hashes and per-seed outputs; refresh versioned summaries |
| GRPO A/B/C execution | PACE GPU smoke, actual SFT adapter paths and finite-reward/update checks |
| Read-then-act loss ablation | Weighted loss exists; run controlled lambda changes if compute allows |
| Detector-to-LLM baseline | Detector/planner checkpoints and comparable inference configuration |
| Multi-seed comparisons and perception gap | Matched B/C checkpoints and five-seed evaluations |
| Failure attribution | Offline analysis beyond stored traces and terminal reasons |
| Synthetic reading augmentation | Generator and leakage-aware sampling policy |
| GRPO comparison arms | C zero-shot initialization control and B action-only reward config are implemented; GPU runs pending |
| Collaborator invitation | Teammate's GitHub username and repository permissions |
| Final report/video | Analyze real runs, reproduce figures and package the final project |

## Evaluation limitations

SFT/zero-shot results described in the milestone are PACE experiments, not new local runs. Evaluation aggregates seeds and records invalid/parse-failure rates; missing B readings score zero. Causal perception-versus-planning attribution still requires analysis. GRPO uses one-step rewards at frozen expert states, not full policy rollouts, and has no reference KL penalty. Evaluation RNG variability is distinct from independent training-run variability. The upstream planner conflates timeout with unsolved search; unknown distances receive no progress reward and cannot justify impossible labels.

Data generation and JSONL loading are eager; interrupted generation does not resume from partial images. Frozen data records screenshot/step hashes. GRPO records config/data signatures, initial adapter hashes, trainable counts, optimizer and sampler/RNG state. PACE software/GPU/job metadata should be archived with each run. Checkpoints are retained and require scratch space; advance signals permit saving at group boundaries but cannot guarantee completion before a hard kill. Current local verification is CPU-only, and remote CI/PACE GPU results must be checked separately.

No license has been selected for original project code. Generated data and screenshots are local artifacts excluded from Git; this repository versions code, documentation and compact result summaries. Upstream material retains its own licensing terms.
