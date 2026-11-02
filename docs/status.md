# Implementation status

## Verified

Real expert generation succeeded for all 1,145 train and 570 validation tasks. The training result matches 8,014 solvable steps plus 200 impossible examples; validation contains 3,924 solvable steps plus 100 impossible examples. A/B/C exports share canonical states and task IDs. Image existence, three-action context and train/validation ID isolation were audited. Six automated tests passed, including actual crafting and impossible termination.

Expert and always-impossible controls were evaluated on the complete 580-task test set and official 117-task subset. See `results/README.md` and `results/verified_runs.json` for measured outcomes. These are simulator sanity controls, not learned-model baselines.

## Pending work and dependencies

| Work | Dependency / limitation |
|---|---|
| Zero-shot Qwen baseline | GPU with weights and inference stack, or configured VLM endpoint |
| A/B/C LoRA SFT | Training loop, processor/collator, assistant-only loss masking, hyperparameters and compute |
| Read-then-act weighted loss | Separate reading/action token masks and chosen weighting; not implemented |
| Detector-to-LLM baseline | Detector/planner checkpoints and comparable inference configuration |
| Multi-seed comparisons and perception gap | Matched B/C checkpoints and five-seed evaluations |
| Failure attribution | Offline analysis beyond stored traces and terminal reasons |
| Synthetic reading augmentation | Generator and leakage-aware sampling policy |
| GRPO | SFT checkpoints, reward implementation, training loop and compute |
| Collaborator invitation | Teammate's GitHub username and repository permissions |
| Milestone report | Intentionally deferred; no report sections drafted |

## Evaluation limitations

Model experiments have not been run. The CLI evaluates one seed at a time; it does not aggregate seeds or compute confidence intervals. The included API adapter expects strict B JSON and a newline `Action:` delimiter; parsing exceptions terminate that episode. Missing B reconstructions do not receive a zero reading score, so always inspect reconstruction coverage. Planner exceptions currently fail the episode before model execution. The simulator's parser handles action validity; traces are retained but invalid-action/loop counts and causal perception-versus-planning labels are not separately summarized.

Data generation and JSONL loading are eager, not streaming. Runs write final JSONL files at completion, so interrupted jobs cannot resume from partial images. Provenance includes upstream task hashes and package version but does not hash every screenshot or capture the model/server/environment configuration. The dependency snapshot is from Windows; CI uses Linux. Current evidence verifies the local environment, not a completed remote CI run.

No license has been selected for original project code. Generated data and screenshots are local artifacts excluded from Git; this repository versions code, documentation and compact result summaries. Upstream material retains its own licensing terms.
