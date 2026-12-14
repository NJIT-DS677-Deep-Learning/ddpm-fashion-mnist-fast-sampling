#!/bin/bash
# Runs AFTER the 8 sweep jobs: builds results/ (tables, figures, verdict), copies the main
# checkpoint for the demo, and executes demo/demo.ipynb in batch mode, saving the notebook
# WITH its outputs (so the demo on GitHub shows every image and number).
# Submitted automatically with a dependency, see the commands in README.md:
#   JOB=$(sbatch --parsable experiments/wulver/sweep_quick.sbatch)
#   sbatch --dependency=afterok:$JOB experiments/wulver/demo.sbatch
#
# >>> BEFORE SUBMITTING: replace the EDIT_ME lines (same values as in sweep_quick.sbatch).
#SBATCH --job-name=ddpm_demo
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-sk3898
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=experiments/wulver/logs/demo_%j.out
#SBATCH --error=experiments/wulver/logs/demo_%j.err

set -euo pipefail
module load Miniforge3
eval "$(conda shell.bash hook)" && conda activate ddpm
echo "demo job $SLURM_JOB_ID host=$(hostname) $(date)"

python experiments/collect.py --main runs/quick_frac1.0 --sweep runs/quick_frac*
cp runs/quick_frac1.0/ddpm.pt results/ddpm_main.pt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 demo/demo.ipynb
echo "demo executed: demo/demo.ipynb now contains all outputs  $(date)"
