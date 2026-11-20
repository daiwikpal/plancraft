# Final project experiment and delivery plan

The goal is to establish whether explicit inventory reconstruction helps visual crafting, whether reliable state improves planning, and whether simulator-feedback GRPO improves on SFT. Run the existing SFT baselines and new GRPO arms under matched evaluation. Keep PACE checkpoints on scratch; version small summaries/configs and copy irreplaceable checkpoints to durable storage before scratch cleanup.

## Experiment priorities

| Priority | Experiment | Question and comparison |
|---|---|---|
| Required | GRPO A, B, C from their SFT adapters | Does simulator feedback improve each condition over its own SFT baseline? |
| Required | SFT B versus zero-shot B reading | H1: does SFT improve inventory F1 and exact match? |
| Required | SFT B versus SFT A | H2: does explicit reconstruction improve solvable success with the same demonstration/training budget? |
| Required for original H3 | GRPO C from SFT versus GRPO C from base | Compare both improvement over their own initialization with equal RL candidate/update budgets. |
| Focused ablation | GRPO B with reading weight 0 versus 0.1 | Does the reading reward improve actions or only transcription? |
| If compute remains | B action-loss weight, visual merger/vision tuning or LoRA | One controlled change at a time, selected on validation. |

For H3 the comparison is `(SR(SFT→GRPO)-SR(SFT)) - (SR(base→GRPO)-SR(base))`, within the same condition. Running only SFT→GRPO cannot establish the full original hypothesis. A C-only initialization experiment establishes that comparison for oracle-text planning; it does not establish the same result for visual A/B. Expand to visual H3 only if budget permits, or narrow the final claim.

## Operational sequence

1. On PACE identify the actual A/B/C adapter directories, save their run configs/logs and verify the shared data freeze. Preserve the exact milestone checkpoints and per-seed results.
2. Run GRPO smoke and saved-adapter reload evaluation for C, B and A. Check one real update, reward diversity, finite gradients, and bounded memory/time. A tied-only smoke is not an update pass.
3. Pilot C, then A/B; inspect the validation performance and `grpo-report` diagnostics. Budget by candidate groups and GPU hours rather than comparing SFT and RL optimizer-step counts directly.
4. Run the matched C initialization experiment and B reading-reward ablation. Freeze weights, stopping budgets and selection policy using validation.
5. Freeze validation-selected adapters and evaluate SFT/GRPO with the same model, image resolution, parser, 30-action cap, sampling temperature and seed list. Use the official 117-task subset for continuity and full 580-task test for final claims, not checkpoint tuning.
6. Preserve result JSON, per-seed traces, config, git commit, freeze hashes, checkpoint hashes, software versions, GPU type and consumed GPU hours. Copy small verified summaries to `results/` and regenerate plots from those files. Do not commit API keys, model weights or raw training images.

## Analysis and figures

- Main table: A/B/C zero-shot, SFT and SFT→GRPO, with actual evaluation seed counts, mean and variation in solvable/overall success, impossible F1, invalid/no-op rates and action efficiency. Reading F1 and inventory exact match apply to B only.
- Difficulty/generalization: easy/medium/hard and unseen-item success; show denominators. Full test contains 128 unseen-item tasks, not 128 solvable unseen tasks.
- Reading/planning comparison: B/C success gap before and after RL. Call it a perception-related gap: observation modality, output length and conditioning also differ, so it is not a causal decomposition of perception errors.
- GRPO diagnostics: reward components, tied-group rate, useful candidate frequency, truncation and planner-unknown rate against updates and sampled groups. Candidate goal rate is not closed-loop task success.
- Qualitative traces: representative corrected reading, valid-but-unhelpful action, false-impossible response, repeated loop and successful multi-step plan. Ground truth can check B's written inventory; A has no explicit reconstruction, so avoid attributing its failures to perception without additional evidence.
- Pair comparisons on the same task IDs/seeds. Evaluation-seed variation measures decoding variability; it is not uncertainty over independent training runs. Report that distinction, and add independent training seeds if compute permits.

## Schedule to the stated December 4 deadline

| Dates | Deliverable |
|---|---|
| November 19–21 | Code integration, reward tests, PACE smoke, checkpoint path verification |
| November 22–25 | GRPO C pilot, A/B runs, validation review and stable reward settings |
| November 26–29 | C initialization control and B reading-reward ablation; fix experiment settings |
| November 30–December 2 | Final matched evaluations, full-test breakdowns, trace analysis and plots |
| December 3–4 | Final report, video/demo, contribution statement, reproducibility package and submission checks |

If GPU access slips, prioritize C and B, matched SFT comparisons and honest negative results. Report A as unrun if it is unrun; do not substitute checkpoint loss or candidate reward for task success. Keep extra detector baselines and large sweeps behind the core experiments.

## Deliverable checklist

- Reproducible code/configs and the PACE commands in `docs/grpo_pace.md`.
- Frozen data identifiers and exact adapter paths/hashes for every reported run.
- Raw per-seed metrics plus aggregate results and denominators.
- Training curves, main comparison, generalization breakdown, reward ablation and trace examples.
- Final method describes frozen-state single-step GRPO, beta=0, full-softmax training sampling and validation selection accurately.
- Report includes actual outcomes for H1–H3, limitations, compute use and each contributor's work; video demonstrates a real saved policy trajectory.
- Check the current course submission requirements for page/video limits and deadline before packaging; this plan does not submit anything automatically.
