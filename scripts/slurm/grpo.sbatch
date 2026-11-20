#!/bin/bash
#SBATCH -J plancraft-grpo
#SBATCH -N1 -n1 --cpus-per-task=6 --mem=64G
#SBATCH -p coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=(A100-80GB|A100-40GB|L40S|H100|H200)
#SBATCH -t 3:00:00
#SBATCH --signal=B:USR1@300
#SBATCH -o logs/slurm-%x-%j.out
# Usage: sbatch scripts/slurm/grpo.sbatch configs/grpo_C.yaml [--smoke]
source scripts/slurm/env.sh "$@"
export PYTHONHASHSEED=0
CONFIG="$1"; shift
# Run as a child and forward the advance time-limit signal to Python. wait may be
# interrupted by USR1: wait again so Slurm does not terminate checkpoint writing.
child=""
trap 'if [ -n "$child" ]; then kill -USR1 "$child" 2>/dev/null || true; fi' USR1
plancraft-vlm grpo --config "$CONFIG" "$@" &
child=$!
status=0
wait "$child" || status=$?
if kill -0 "$child" 2>/dev/null; then
  status=0
  wait "$child" || status=$?
fi
exit "$status"
