#!/bin/bash
#SBATCH -J plancraft-train
#SBATCH --mail-user=dpal32@gatech.edu
#SBATCH --mail-type=ALL
#SBATCH -N1 -n1 --cpus-per-task=6 --mem=64G
#SBATCH -p coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=(A100-80GB|A100-40GB|L40S|H100|H200)
#SBATCH -t 3:00:00
#SBATCH -o logs/slurm-%x-%j.out
# Usage: sbatch scripts/slurm/train.sbatch configs/sft_A.yaml
# A 5-step smoke run (train, save, reload, 3-task eval) runs first and stops the job early on any bug.
# Resubmitting the same command resumes from the last checkpoint.
source scripts/slurm/env.sh "$@"
CONFIG="$1"
if [ ! -f "outputs/$(basename "$CONFIG" .yaml)_smoke/run_summary.json" ]; then
  plancraft-vlm train --config "$CONFIG" --smoke --no-resume
  plancraft-vlm evaluate --config "$CONFIG" --smoke --adapter "outputs/$(basename "$CONFIG" .yaml)_smoke/adapter"
fi
plancraft-vlm train --config "$CONFIG"
