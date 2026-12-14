#!/bin/bash
# Diagnostic on the 100% model: which factor broke DDPM ancestral sampling in the first run?
#   first run (A): bf16, no x0 clipping -> FID ~321 at 1000 steps   (results_bf16.json)
#   task 0 (B):    fp32, no x0 clipping -> isolates precision
#   task 1 (C):    bf16, x0 clipping    -> isolates clipping
#   final run (D): fp32, x0 clipping    (resample_fp32.sbatch)
# DDPM ancestral only, at 1000 and 50 steps, 2,000 images each. Separate result files and
# sample folders, so nothing from the final run is overwritten.
#SBATCH --job-name=ddpm_diag
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-sk3898
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --output=experiments/wulver/logs/diag_%A_%a.out
#SBATCH --error=experiments/wulver/logs/diag_%A_%a.err

set -euo pipefail
RUN=runs/quick_frac1.0
module load Miniforge3
eval "$(conda shell.bash hook)" && conda activate ddpm
if [ "$SLURM_ARRAY_TASK_ID" = "0" ]; then
  TAG=fp32_noclip; FLAGS="--fp32 --no_clip"
else
  TAG=bf16_clip;   FLAGS=""
fi
echo "diagnostic $TAG job $SLURM_JOB_ID host=$(hostname) $(date)"
python src/evaluate.py --run "$RUN" --n 2000 --samplers ddpm --steps 1000 50 --seeds 0 --skip_vae \
  $FLAGS --out_name results_diag_${TAG}.json --samples_dir samples_diag_${TAG}
echo "done $(date)"
