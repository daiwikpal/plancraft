#!/bin/bash
#SBATCH -J plancraft-smoke
#SBATCH --mail-user=dpal32@gatech.edu
#SBATCH --mail-type=ALL
#SBATCH -N1 -n1 --cpus-per-task=4 --mem=48G
#SBATCH -p coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=nvidia-gpu
#SBATCH -t 0:30:00
#SBATCH -o logs/slurm-%x-%j.out
# 3-task zero-shot smoke test for A, C, B.
source scripts/slurm/env.sh "$@"
for c in A C B; do plancraft-vlm evaluate --config configs/zeroshot_$c.yaml --smoke; done
