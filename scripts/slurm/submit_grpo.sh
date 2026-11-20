#!/bin/bash
# Submit independent A/B/C runs. No automatic test evaluation or hyperparameter selection.
set -euo pipefail
mkdir -p logs
if [ "$#" -eq 0 ]; then set -- A B C; fi
for item in "$@"; do
  case "$item" in A|B|C) ;; *) echo "Expected A, B or C" >&2; exit 2;; esac
  sbatch -J "grpo_$item" scripts/slurm/grpo.sbatch "configs/grpo_$item.yaml"
done
