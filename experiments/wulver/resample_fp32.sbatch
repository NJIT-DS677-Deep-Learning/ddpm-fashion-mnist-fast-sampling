#!/bin/bash
# FINAL sampling for all 4 trained DDPMs: fp32 precision + x0 clipping in the ancestral sampler
# (as in the official DDPM code, clip_denoised=True). No retraining.
# Why: the first run (bf16 sampling, ancestral sampler without x0 clipping) gave DDPM FID ~330 at
# every step count, while DDIM (which clips x0) from the SAME checkpoints gave ~50.
# The first run's results are kept as results_bf16.json / samples_bf16/ for the report.
#   tasks 0-3 -> 10% / 25% / 50% / 100%
#SBATCH --job-name=ddpm_fp32
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-sk3898
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=experiments/wulver/logs/fp32_%A_%a.out
#SBATCH --error=experiments/wulver/logs/fp32_%A_%a.err

set -euo pipefail
FRACS=(0.1 0.25 0.5 1.0)
FRAC=${FRACS[$SLURM_ARRAY_TASK_ID]}
RUN=runs/quick_frac${FRAC}
module load Miniforge3
eval "$(conda shell.bash hook)" && conda activate ddpm
echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID frac=$FRAC (fp32 + x0 clipping) host=$(hostname) $(date)"
if [ -f "$RUN/results.json" ] && [ ! -f "$RUN/results_bf16.json" ]; then
  mv "$RUN/results.json" "$RUN/results_bf16.json"
  mkdir -p "$RUN/samples_bf16" && mv "$RUN"/samples/ddpm_* "$RUN"/samples/ddim_* "$RUN/samples_bf16/" 2>/dev/null || true
fi
python src/evaluate.py --run "$RUN" --n "${N_FID:-2000}" --steps 1000 250 100 50 10 --seeds 0 --skip_vae --fp32 --resume
sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,State,Elapsed,ExitCode
echo "done $(date)"
