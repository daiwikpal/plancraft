#!/bin/bash
#SBATCH -J plancraft-eval
#SBATCH --mail-user=dpal32@gatech.edu
#SBATCH --mail-type=ALL
#SBATCH -N1 -n1 --cpus-per-task=4 --mem=48G
#SBATCH -p coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=nvidia-gpu
#SBATCH -t 3:00:00
#SBATCH -o logs/slurm-%x-%j.out
# Usage: sbatch scripts/slurm/eval.sbatch configs/zeroshot_A.yaml [configs/zeroshot_B.yaml ...] [-- extra evaluate args]
# Each config is smoke-tested on 3 tasks, then evaluated over the config's split and seeds.
# Seeds already finished are skipped, so resubmitting continues where a job stopped.
source scripts/slurm/env.sh "$@"
CONFIGS=(); EXTRA=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; EXTRA=("$@"); break; fi
  CONFIGS+=("$1"); shift
done
for CONFIG in "${CONFIGS[@]}"; do
  [ -n "${SKIP_SMOKE:-}" ] || plancraft-vlm evaluate --config "$CONFIG" --smoke "${EXTRA[@]}"
  plancraft-vlm evaluate --config "$CONFIG" "${EXTRA[@]}"
done
