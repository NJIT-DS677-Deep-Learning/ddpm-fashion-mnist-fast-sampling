#!/usr/bin/env bash
# Main experiment (100% data) on a single local GPU, with the same settings as our Wulver runs:
# U-Net width 32, 5k training steps, 3 VAE variances, all 10 sampling settings, 2,000 images per FID.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${RUN:-runs/main}
mkdir -p "$RUN"
python src/train_ddpm.py --frac 1.0 --ch 32 --train_steps 5000 --warmup 500 --log_every 500 --out "$RUN"
for S2 in 0.03 0.1 0.3; do
  python src/train_vae.py --frac 1.0 --sigma2 $S2 --train_steps 5000 --out "$RUN"
done
python src/evaluate.py --run "$RUN" --n 2000 --steps 1000 250 100 50 10 --seeds 0 --fp32 --resume
python experiments/collect.py --main "$RUN"
