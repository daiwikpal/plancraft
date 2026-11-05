#!/bin/bash
# Milestone pipeline: zero-shot A/B/C (test.small x 5 seeds) runs in parallel with SFT A and SFT B training;
# each SFT eval (val checkpoint selection, then test.small x 5 seeds) starts when its training succeeds.
# Running GPU-hours stay under ICE's 32 GPU-hour cap: 6 + 8 + 8 while training, then 6 + 6 for the evals.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
zs=$(sbatch --parsable -J zeroshot scripts/slurm/eval.sbatch configs/zeroshot_A.yaml configs/zeroshot_C.yaml configs/zeroshot_B.yaml)
ta=$(sbatch --parsable -J train-sft_A scripts/slurm/train.sbatch configs/sft_A.yaml)
tb=$(sbatch --parsable -J train-sft_B scripts/slurm/train.sbatch configs/sft_B.yaml)
ea=$(sbatch --parsable -J eval-sft_A --dependency=afterok:$ta scripts/slurm/eval.sbatch configs/sft_A.yaml -- --select-checkpoint)
eb=$(sbatch --parsable -J eval-sft_B --dependency=afterok:$tb scripts/slurm/eval.sbatch configs/sft_B.yaml -- --select-checkpoint)
echo "zeroshot=$zs train_A=$ta train_B=$tb eval_A=$ea eval_B=$eb" | tee -a logs/submitted.txt
