#!/bin/bash
# Perturbation study (data-scale sweep) on Wulver, following our Milestone-2 plan:
# "Each configuration (data size x model) will run as its own batch job."
#   tasks 0-3: DDPM at 10% / 25% / 50% / 100%   tasks 4-7: VAE at 10% / 25% / 50% / 100%
# For every data size: the full sampling sweep, DDPM ancestral (respaced) and DDIM at
# 1000/250/100/50/10 steps, FID vs the 10k test set, plus the noise floor.
# Size settings: U-Net width 32 (1.6M params),
# 5k training steps, 2,000 generated images per FID, 1 sampling seed. Only --frac differs.
# The VAE is given a fair chance at every data size: 3 decoder variances, best picked on
# held-out TRAIN images (never the test set).
# Submit from the repo root:   sbatch experiments/wulver/sweep_quick.sbatch
# Resumable: if a task hits the time limit, submit again; finished work is skipped.
#
# >>> BEFORE SUBMITTING: replace the EDIT_ME lines with the --account / --qos lines (and
# >>> --gres if different) from the hello_gpu.sh that already ran (job 1546712).
#SBATCH --job-name=ddpm_sweep
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-sk3898
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-7
#SBATCH --output=experiments/wulver/logs/sweep_%A_%a.out
#SBATCH --error=experiments/wulver/logs/sweep_%A_%a.err

set -euo pipefail
FRACS=(0.1 0.25 0.5 1.0)
ID=$SLURM_ARRAY_TASK_ID
FRAC=${FRACS[$((ID % 4))]}
MODEL=$([ "$ID" -lt 4 ] && echo ddpm || echo vae)
RUN=runs/quick_frac${FRAC}
STEPS=${TRAIN_STEPS:-5000}
NFID=${N_FID:-2000}
mkdir -p "$RUN" experiments/wulver/logs

module load Miniforge3
eval "$(conda shell.bash hook)" && conda activate ddpm
echo "job $SLURM_JOB_ID task $ID model=$MODEL frac=$FRAC steps=$STEPS n_fid=$NFID host=$(hostname) $(date)"
nvidia-smi

if [ "$MODEL" = "ddpm" ]; then
  python src/train_ddpm.py --frac "$FRAC" --ch "${CH:-32}" --train_steps "$STEPS" --warmup 500 --log_every 500 --out "$RUN"
  python src/evaluate.py --run "$RUN" --n "$NFID" --steps 1000 250 100 50 10 --seeds 0 --skip_vae --resume
else
  for S2 in 0.03 0.1 0.3; do
    python src/train_vae.py --frac "$FRAC" --sigma2 $S2 --train_steps "$STEPS" --out "$RUN"
  done
  python src/evaluate.py --run "$RUN" --n "$NFID" --seeds 0 --skip_ddpm --out_name results_vae.json --resume
fi

sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Partition,Account,State,Elapsed,ExitCode
echo "done $(date)"
