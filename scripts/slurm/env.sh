# Sourced by every sbatch script: environment on scratch, offline HF cache, job metadata in the log.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
module load anaconda3 >/dev/null 2>&1 || true
export PLANCRAFT_ENV="${PLANCRAFT_ENV:-$HOME/scratch/plancraft-env}"
export PATH="$PLANCRAFT_ENV/bin:$PATH"
export HF_HOME="${HF_HOME:-$HOME/scratch/huggingface}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date); args: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
python -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))"
