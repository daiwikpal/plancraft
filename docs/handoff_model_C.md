# Handoff: training and evaluating Model C (oracle text, SFT)

Model C = same Qwen2.5-VL-3B-Instruct + LoRA, but the input is the **true inventory as text** (no image). It is the oracle for the perception gap: `delta_perc = SR(C) - SR(B)`. Everything needed is already wired; you mostly run commands. Do not change anything that affects A/B comparability (see "Do not change").

## What C sees and predicts
- Input: `Craft an item of type: X`, then `inventory:` with lines like ` - oak_log [I1] quantity 3` (Plancraft's own text format), the last 3 actions, and one instruction line. No image is passed.
- Target: one action, e.g. `move: from [I1] to [A1] with quantity 1` or `impossible: `.
- B's written reading is the same string as C's input, so B's "act" half is exactly C's input.
- Defined in `src/plancraft_vlm/prompts.py` (`user_text`, `build_messages`, `target_segments`, condition `"C"`).

## One-time setup from scratch (ICE login node, no GPU needed, about 30-40 min)
Connect to the GT VPN, `ssh <user>@login-ice.pace.gatech.edu`, then:
```bash
cd ~/scratch
git clone https://github.com/hbogdanov/plancraft.git && cd plancraft   # or use the existing checkout
bash scripts/setup_ice.sh
```
`setup_ice.sh` does everything and is safe to re-run (finished steps are skipped):
1. Creates a conda env at `~/scratch/plancraft-env` (Python 3.11) and installs torch 2.8.0 (CUDA 12.8 wheels), then `pip install -e '.[dev,train]'` (transformers 4.57.1, peft 0.17.1, accelerate, plancraft 0.4.9). Everything stays on scratch because the home quota is small.
2. Downloads **Qwen/Qwen2.5-VL-3B-Instruct** (about 7 GB) into `~/scratch/huggingface` with `hf download`. Compute nodes run offline (`HF_HUB_OFFLINE=1`), so the download must happen here.
3. Generates the expert training data (CPU only) with Plancraft's planner: `plancraft-vlm generate --split train|val --out data/v1/<split>`, which writes screenshots plus `steps.jsonl`.
4. Freezes it: `plancraft-vlm freeze --root data/v1` writes `data/v1/FROZEN.json` with counts and sha256 hashes and caches expert plan lengths. Expected counts: 8,214 train and 4,024 val examples; freeze fails otherwise. `data/` is gitignored, so each person regenerates it once.
5. Runs `plancraft-vlm verify` and the quick CPU tests.

Each new terminal (or sbatch script, which does this itself):
```bash
module load anaconda3
export PATH=~/scratch/plancraft-env/bin:$PATH HF_HOME=~/scratch/huggingface HF_HUB_OFFLINE=1
```
Manual download if needed: `HF_HOME=~/scratch/huggingface ~/scratch/plancraft-env/bin/hf download Qwen/Qwen2.5-VL-3B-Instruct`. If you already have the frozen data on shared scratch, you can skip step 3-4 by copying `data/v1` instead (then run `plancraft-vlm verify --root data/v1`).

## Files you may edit
| File | Why |
|---|---|
| `configs/sft_C.yaml` | Run settings for C only. Anything except `data` can be overridden here. |
| `configs/zeroshot_C.yaml` | Zero-shot C baseline config (already exists, no adapter). |

Typical overrides in `sft_C.yaml`:
```yaml
name: sft_C
condition: C
adapter: outputs/sft_C/adapter
lora:
  train_merger: false      # keep: C has no image, so the merger gets no gradient
train:
  max_steps: 400           # same budget as A/B unless you document a change
```
C's sequences are short (max 857 tokens vs 1,500 for B), so you can raise `train.batch_size` (e.g. 8, `grad_accum: 2`, keeping effective batch 16) if memory allows.

## Do not change
- `data:` in `configs/base.yaml` (frozen; the loader rejects overrides). All conditions must use the same `steps.jsonl` and `impossible_oversample`.
- `lora.r/alpha`, learning rate, `max_steps`, seeds, `eval.*` in `base.yaml`, unless A/B are re-run too.
- `src/plancraft_vlm/prompts.py` for A/B-affecting changes (it is shared). Edit only the `C` branches.
- Never use the test split for choosing hyperparameters or checkpoints.

## Train (GPU needed; use a batch job)
```bash
cd ~/scratch/plancraft
sbatch -J train_C scripts/slurm/train.sbatch configs/sft_C.yaml
```
- The script first runs a 5-step smoke train + 3-task eval (skipped if `outputs/sft_C_smoke/run_summary.json` exists), then the full run.
- Jobs are limited to 3 hours and email dpal32@gatech.edu (edit `--mail-user` in `scripts/slurm/*.sbatch` for your address). Checkpoints are saved every 100 steps; if the job times out, run the same `sbatch` command again and it resumes from the last checkpoint.
- Need an NVIDIA GPU: the scripts request `--constraint=(A100-80GB|A100-40GB|L40S|H100|H200)` on `coc-gpu,ice-gpu`. Slower cards (RTX 6000, V100) work but are about 65 s/step for A/B, too slow for the full run.
- Outputs: `outputs/sft_C/adapter/`, `outputs/sft_C/train_log.csv`, `outputs/sft_C/run_summary.json`.

## Evaluate
```bash
# zero-shot C baseline (no adapter), 3 seeds on test.small:
sbatch -J zs_C scripts/slurm/eval.sbatch configs/zeroshot_C.yaml
# fine-tuned C: pick the best checkpoint on 30 val tasks, then test.small x 3 seeds:
sbatch -J eval_C scripts/slurm/eval.sbatch configs/sft_C.yaml -- --select-checkpoint
```
- Results: `results/sft_C_test.small.json` (mean and std over seeds), checkpoint choice in `results/sft_C_selection.json`, per-episode traces in `outputs/eval/sft_C/test.small/seed*/episodes.jsonl`.
- Seeds already finished are skipped when you resubmit.
- Compare against `results/sft_B_test.small.json` and `results/zeroshot_*_test.small.json`. `delta_perc` = `solvable_success_rate_mean` of C minus B.

## Interactive/debug (notebook or terminal on a GPU node)
```python
from plancraft_vlm.config import load_config
from plancraft_vlm.train import train_sft
from plancraft_vlm.evaluate import evaluate_config
cfg = load_config("sft_C.yaml", {"smoke": True})   # smoke = 5 steps, 3 eval tasks
train_sft(cfg, resume=False)
evaluate_config(cfg, adapter="outputs/sft_C_smoke/adapter")
```

## Troubleshooting
- `CUDA out of memory`: lower `train.batch_size` and raise `grad_accum` to keep effective batch 16; for eval lower `eval.batch_size` (currently 16).
- `Found no NVIDIA driver`: the job landed on an AMD node; keep `--constraint` on an NVIDIA GPU type.
- Length assertion (`SequenceTooLong`): nothing is truncated by design; raise `train.max_len` only if a change to the prompt pushes past 2048.
- Weighted-loss code is verified only on transformers 4.57.1; do not upgrade.
- Tests: `python -m pytest -q` (CPU). `tests/test_weighted_loss.py` checks that batch 16x1 and 4x4 give identical updates.

## Where things live
- `src/plancraft_vlm/`: `prompts.py` (inputs/targets/parsing), `collator.py` (assistant-only loss masking, no truncation), `train.py` (weighted-loss trainer), `qwen_agent.py` (batched inference), `runner.py` (`run_batched`), `evaluate.py`, `analysis.py`, `freeze.py`.
- `configs/`: `base.yaml` + one file per run.
- `scripts/slurm/`: `train.sbatch`, `eval.sbatch`, `smoke.sbatch`.
