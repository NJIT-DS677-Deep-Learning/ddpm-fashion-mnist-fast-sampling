#!/usr/bin/env bash
# Run ONCE on a Wulver *login* node (compute nodes may not have internet access).
# Creates the conda env, downloads Fashion-MNIST, and caches the FID Inception weights.
set -euo pipefail
module load Miniforge3
conda create -y -n ddpm python=3.11
eval "$(conda shell.bash hook)" && conda activate ddpm
pip install torch torchvision pytorch-fid scipy matplotlib jupyter nbconvert ipykernel
cd "$(dirname "$0")/../.."
python -c "from torchvision import datasets; [datasets.FashionMNIST('data', train=t, download=True) for t in (True, False)]"
python -c "from pytorch_fid.inception import InceptionV3; InceptionV3([3])"   # caches weights in ~/.cache/torch
echo "prep done"
