#!/bin/bash
# One-time setup on a PACE ICE login node (no GPU needed): env, Qwen download, data generation + freeze.
# Usage: bash scripts/setup_ice.sh            (run from the repo root; safe to re-run, finished steps are skipped)
set -euo pipefail
cd "$(dirname "$0")/.."
SCRATCH="${SCRATCH:-$HOME/scratch}"
ENV="$SCRATCH/plancraft-env"
export HF_HOME="${HF_HOME:-$SCRATCH/huggingface}" PIP_CACHE_DIR="$SCRATCH/.cache/pip" CONDA_PKGS_DIRS="$SCRATCH/.conda_pkgs"
module load anaconda3

if [ ! -x "$ENV/bin/python" ]; then
  conda create -p "$ENV" python=3.11 -y
  "$ENV/bin/pip" install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
fi
"$ENV/bin/pip" install -e '.[dev,train]'

"$ENV/bin/hf" download Qwen/Qwen2.5-VL-3B-Instruct
echo "Qwen cached under $HF_HOME"

mkdir -p logs data/v1
if [ ! -f data/v1/FROZEN.json ]; then
  "$ENV/bin/plancraft-vlm" generate --split train --out data/v1/train > logs/gen_train.log 2>&1 &
  "$ENV/bin/plancraft-vlm" generate --split val --out data/v1/val > logs/gen_val.log 2>&1 &
  wait
  "$ENV/bin/plancraft-vlm" freeze --root data/v1 > logs/freeze.log
fi
"$ENV/bin/plancraft-vlm" verify --root data/v1
"$ENV/bin/python" -m pytest -q tests/test_core.py tests/test_prompts.py
echo "Setup complete. Activate with: export PATH=$ENV/bin:\$PATH HF_HOME=$HF_HOME"
