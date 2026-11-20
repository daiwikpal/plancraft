# GRPO on PACE for A B and C

This stage continues the existing SFT adapters using simulator-scored candidate actions. It uses the same Qwen model, shared prompts/parser, frozen train states, inventory format, and downstream evaluation as SFT. Checkpoints and GPU outputs stay on PACE scratch. Start with a smoke run for each condition, then pilot C before spending a full budget on A/B.

## Prerequisites and paths

On your existing PACE checkout, update the code and activate the existing pinned environment. No TRL install or Transformers upgrade is required. GRPO uses PyTorch 2.8.0, Transformers 4.57.1 and PEFT 0.17.1 from the `train` extra. Run from the repository root:

```bash
git pull --ff-only
module load anaconda3
export PLANCRAFT_ENV="${PLANCRAFT_ENV:-$HOME/scratch/plancraft-env}"
export PATH="$PLANCRAFT_ENV/bin:$PATH"
export HF_HOME="${HF_HOME:-$HOME/scratch/huggingface}"
export HF_HUB_OFFLINE=1
mkdir -p logs
python -m pip install --no-deps -e . --no-build-isolation
plancraft-vlm verify --root data/v1
ls outputs/sft_{A,B,C}/adapter/adapter_config.json
```

The base model must already be cached. If an offline install lacks build dependencies, install them on the login node with network access before submitting. For a brand-new environment use `scripts/setup_ice.sh` on the login node. Do not rerun SFT merely because the local laptop has no adapters.

Default initial checkpoints are `outputs/sft_A/adapter`, `outputs/sft_B/adapter` and `outputs/sft_C/adapter`. If your validation-selected adapters live elsewhere, change only the corresponding `grpo.init_adapter` in a new config. `adapter:` is the GRPO output used by evaluation, not its SFT initialization. Initial adapter hashes enter the resume signature, so retain those source files unchanged. The loader enables training on saved adapters and preserves their saved merger parameters. C keeps `train_merger: false`.

## Smoke and train

```bash
sbatch -J grpo_C_smoke scripts/slurm/grpo.sbatch configs/grpo_C.yaml --smoke
sbatch -J grpo_B_smoke scripts/slurm/grpo.sbatch configs/grpo_B.yaml --smoke
sbatch -J grpo_A_smoke scripts/slurm/grpo.sbatch configs/grpo_A.yaml --smoke
```

Smoke uses two candidates, at most eight attempted groups, and targets one optimizer update. It writes `outputs/grpo_<condition>_smoke`. Check `run_summary.json`: `updates` must reach 1 for an update smoke pass. An `attempt_budget` result means all sampled groups tied; execution may work but learning has not been demonstrated. Inspect candidate logs before increasing the budget. These jobs are explicitly submitted; the production job does not silently rerun training smoke tests.

After checking the smoke outputs, load and evaluate each saved smoke adapter:

```bash
sbatch scripts/slurm/eval.sbatch configs/grpo_C.yaml -- --smoke --adapter outputs/grpo_C_smoke/adapter
sbatch scripts/slurm/eval.sbatch configs/grpo_B.yaml -- --smoke --adapter outputs/grpo_B_smoke/adapter
sbatch scripts/slurm/eval.sbatch configs/grpo_A.yaml -- --smoke --adapter outputs/grpo_A_smoke/adapter
```

Then submit the full pilots:

```bash
sbatch -J grpo_C scripts/slurm/grpo.sbatch configs/grpo_C.yaml
# Or independent runs for all three once smoke passes:
bash scripts/slurm/submit_grpo.sh A B C
```

Defaults: 100 non-tied optimizer updates, at most 500 attempted groups, eight samples per group, learning rate 5e-6, gradient norm limit 1, and checkpoints every 10 updates. Each update averages the eight candidates' losses; it is not the same batch budget as SFT. Compare RL arms with the same update AND sampled-group/candidate budget and report consumed GPU time. The state sampler draws with replacement from frozen train steps; long trajectories therefore contribute more states. The shared impossible oversampling factor is preserved.

## Algorithm and reward contract

For one frozen state, draw eight fresh full-softmax completions, score each candidate on an independent replay, normalize rewards within the group, and make one optimizer update. Prompt, padding, and post-EOS tokens are excluded. Exact generated token IDs are reused for probability computation; no completion retokenization is used. The first EOS is included. No-EOS completions at the token cap receive the invalid penalty, replacing all other bonuses.

The objective is the original-style per-completion token mean of the clipped policy-ratio surrogate, then the group mean. Old log probabilities are measured before all updates; dropout is disabled. One update per group means the ratio begins at 1 and clipping is normally inactive. There is explicitly **no reference-policy KL term** (`beta: 0`); this is a documented memory-saving configuration, not a claim of KL-constrained training. Sampling is fixed at temperature 1, top-p 1, top-k disabled and repetition penalty 1 so behavior and optimized probabilities agree. Evaluation retains the existing temperature 0.6. Nonzero beta or another training temperature is rejected rather than silently misimplemented.

| Component | Default | Meaning |
|---|---:|---|
| Progress | 1.0 | `clip(d_before - d_after, -1, 1)` over remaining expert action lengths |
| Goal | 1.0 | Target obtained outside output slot |
| Impossible | +1 / -1 | Correct / false declaration using frozen task label |
| Invalid | -0.5 | Parser failure, rejected action, or no state change |
| Reading | 0.1 x F1 | B only, strict parse required, tuples match exact slot/item/quantity |

Missing B reconstructions get no bonus. A parser-successful false-impossible B answer can earn at most 0.1 reading bonus against a -1 penalty. Rewards and each component are saved separately. Some partial reading differences can still produce learning without action progress, so run the B reading-reward ablation.

The planner is a heuristic reference. Upstream returns the same unresolved result on timeout and failure, so unresolved distances contribute **zero progress**, not an invented infinite distance or proof of impossibility. The `distance_unknown` flag makes this visible. Known impossible tasks skip planner-distance rewards. No-op actions incur the invalid penalty even if they are syntactically legal. Candidate replay restores inventory plus crafting ingredient bookkeeping; candidates cannot modify the original state or one another. Queries use a bounded in-memory LRU cache keyed by target and full slotted inventory.

This is on-policy completion sampling at fixed expert states, not full on-policy episode training. It does not teach recovery from policy-induced states automatically. Do not describe these runs as multi-turn GRPO. A rollout-state curriculum would be a separate implementation/ablation.

## Monitoring and resume

```bash
squeue -u "$USER"
tail -f logs/slurm-grpo_C-<jobid>.out
plancraft-vlm grpo-report --run outputs/grpo_C
cat outputs/grpo_C/run_summary.json
```

Outputs include `groups.jsonl` (candidate texts, parsed actions, components, truncation, ties, reward and loss), `grpo_diagnostics.json`, `config.json`, `signature.json`, `run_summary.json`, `adapter/`, and `checkpoints/checkpoint-N/`. Candidate diagnostics are training-state metrics, never task-success estimates. A zero mean initial surrogate loss is expected when normalized advantages cancel; inspect gradient updates and closed-loop validation, not loss alone.

Checkpoints contain adapter/merger, processor, optimizer, sampler and CPU/CUDA RNG state. A temporary directory is atomically renamed after writing a completion marker; partial directories are ignored. Tied attempts refresh checkpoint RNG/counters even without a model update. A restarted process discards uncommitted crash-tail log attempts. Only load trusted local checkpoint state because optimizer/RNG restoration uses pickle-compatible PyTorch state.

The job requests a 3-hour GPU allocation, forwards Slurm's five-minute advance signal, and normally stops new groups after 9,600 seconds. It saves at the next group boundary. A slow group/planner can overrun that margin; periodic complete checkpoints still permit recovery after a hard kill. Resubmit the **same command** to resume. Do not launch two jobs for the same run/output path. No automatic requeue is enabled.

`status: paused` is a clean resumable stop, `complete` means the update budget was reached, and `attempt_budget` means the hard group-attempt cap was reached. The command may exit successfully for all three statuses; always inspect the summary before evaluating or calling training complete. `--no-resume` requires a fresh output directory. Increase `max_updates`, `max_attempts` or wall time to extend a run; changing rewards, model, initialization, data or optimizer settings requires a **new name/output config**. Completed checkpoints are retained, so monitor scratch usage; the optimizer snapshots can be substantial.

## Validation and final evaluation

```bash
# Select on the frozen validation subset and evaluate the selected checkpoint:
SKIP_SMOKE=1 sbatch scripts/slurm/eval.sbatch configs/grpo_C.yaml -- --select-checkpoint
```

Repeat for A/B. Do not evaluate an actively changing run directory. The existing selector uses overall validation success, then solvable success to break ties; keep this rule fixed across SFT/GRPO and disclose it. `checkpoint-0` is the unchanged initialization and may legitimately win. To check validation before any test evaluation, call the evaluator with explicit `--split val --seeds 0 --limit 30 --tag pilot-v1`; this is a prefix pilot, distinct from the selector's strided validation subset. Use a unique tag for a changed checkpoint to avoid reusing cached evaluation.

For final test runs, first read the selected checkpoint from `results/grpo_C_selection.json`, then pass that exact adapter with a new final tag, matching seeds and settings to SFT:

```bash
SKIP_SMOKE=1 sbatch scripts/slurm/eval.sbatch configs/grpo_C.yaml -- --adapter outputs/grpo_C/checkpoints/checkpoint-100 --split test.small --seeds 0 1 2 --tag final-small
SKIP_SMOKE=1 sbatch scripts/slurm/eval.sbatch configs/grpo_C.yaml -- --adapter outputs/grpo_C/checkpoints/checkpoint-100 --split test --seeds 0 1 2 --tag final-full
```

`checkpoint-100` is an example only: replace it with the validation-selected path. Evaluation seed aggregation includes previously completed configured seeds for the same tag; use fresh tags and inspect actual `seeds` in the result. Keep original SFT comparison results, and use the same evaluation seeds across all arms. Do not tune based on repeated `test.small` outcomes. Full test reports hard tasks and the 128 explicitly labeled unseen-item tasks.

## Optional focused arms

`configs/grpo_B_action_only.yaml` removes reading reward while preserving the B output target. `configs/grpo_C_zeroshot.yaml` initializes a fresh LoRA policy from the base model for H3. Submit both through the same GRPO job. They have the same default budgets as their SFT-initialized counterparts. If zero-shot groups keep tying, report that outcome with attempted candidates and elapsed time; it is not evidence of a successful RL update. To test another training seed or reward weight, copy a config, give it a unique `name` and `adapter` output, and change only the intended setting.

## Troubleshooting

- Missing SFT adapter: set `grpo.init_adapter` to the real PACE path; do not change `adapter` to the SFT path.
- OOM: candidates are already processed sequentially. Start with C, confirm checkpointing is active, use a larger-memory GPU, or reduce B token budget in a separately named ablation and report the truncation effect. Do not lower token caps silently.
- Many ties: inspect correct-impossible dominance, all-invalid outputs and the sampled state mix. Test reward cases before changing weights. More attempts do not fix a policy that never proposes distinguishable actions.
- Unknown distances: inspect logged states and planner behavior; do not reward unresolved searches as correct impossibility.
- Unchanged model: confirm updates > 0 and trainable LoRA/merger counts. The smoke reload and CPU probability/gradient tests cover the loading path, but the full GPU path must still pass on PACE.

Implementation references: [Transformers 4.57.1 generation](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/text_generation), [PEFT model loading](https://huggingface.co/docs/peft/v0.17.0/en/package_reference/peft_model), and [GRPO objective background](https://huggingface.co/docs/trl/grpo_trainer). This project uses its own loop, not TRL's current default loss or dependency stack.
