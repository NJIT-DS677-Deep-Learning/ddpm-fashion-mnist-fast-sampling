# Learning to Denoise: What Makes a DDPM Generate Good Images?

> **Claim.** We claim that a DDPM sampled with only 50 steps keeps its FID within 10% of full 1,000-step sampling on Fashion-MNIST, and we will test it against a VAE baseline on Fashion-MNIST.

**Result: the claim does not hold.** At 50 steps the FID is 22% worse than at 1000 steps with the ancestral sampler (45.0 vs. 37.0) and 46% worse with DDIM (54.2). Quality stays within 10% down to about 250 steps. Even at 50 steps the DDPM is much better than the VAE baseline (FID 67.0).

DS 677 Deep Learning, NJIT, Fall 2026, Research track
Sandeep Chowdary Kotapati, Sukesh Reddy Rayalacheruvu

| | |
|---|---|
| Report (PDF) | [`report/DS677_DDPM_report.pdf`](report/DS677_DDPM_report.pdf) |
| Video presentation | [Google Drive](https://drive.google.com/file/d/1HYfECk1vB7kCFu5Tuaz8gSR5O_VJ5NPp/view?usp=sharing) |
| Demo notebook | [`demo/demo.ipynb`](demo/demo.ipynb) |
| All results | [`results/RESULTS.md`](results/RESULTS.md) |
| Paper | Ho, Jain & Abbeel, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), NeurIPS 2020 |
| Dataset | [Fashion-MNIST](https://huggingface.co/datasets/zalando-datasets/fashion_mnist) (60,000 training and 10,000 test images, 28×28 grayscale, 10 classes) |

---

## What we did

A DDPM generates an image by running a denoising network 1000 times in a row, which makes sampling slow. We wanted to know how much image quality is really lost if we sample from the same trained model with far fewer steps.

1. We trained a DDPM from scratch on Fashion-MNIST (U-Net noise predictor, T = 1000, linear β schedule, ε-prediction with the paper's L_simple loss).
2. We sampled the **same checkpoint** with 1000, 250, 100, 50 and 10 steps using two samplers that need no retraining:
   - **Ancestral sampling with timestep respacing** (Nichol & Dhariwal, 2021): the paper's stochastic sampler, run on an evenly spaced subset of timesteps.
   - **DDIM** with η = 0 (Song et al., 2021): a deterministic sampler that takes larger steps.
3. We measured FID against the 10,000 test images for each setting and compared it with the 1000-step result.
4. Baseline: a convolutional **VAE** trained on the same data for the same number of steps, with its decoder variance tuned on held-out training images.
5. Perturbation study (data-scale sweep): we repeated everything with models trained on **10%, 25%, 50% and 100%** of the training set, keeping everything else fixed.
6. Everything ran as **batch jobs on NJIT's Wulver cluster** (one Slurm job per data size and model).

We also computed a **noise floor**: the FID between 2,000 real training images and the test set (7.96). It shows how much of a difference between two FIDs is just measurement noise.

## Results

Model trained on 100% of the data (2,000 generated images per FID, one seed). "Ratio" is the FID divided by the ancestral sampler at 1000 steps; our tolerance was 1.10.

| Sampler | Steps | FID | Ratio | ms / image* |
|---|---|---|---|---|
| Ancestral | 1000 | **37.03** | 1.000 | 294.3 |
| Ancestral | 250 | 39.17 | 1.058 | 72.6 |
| Ancestral | 100 | 41.76 | 1.128 | 29.6 |
| Ancestral | **50** | **45.02** | **1.216** | 14.8 |
| Ancestral | 10 | 60.64 | 1.638 | 3.0 |
| DDIM | 1000 | 49.71 | 1.343 | 283.6 |
| DDIM | **50** | **54.23** | **1.465** | 13.9 |
| DDIM | 10 | 88.64 | 2.394 | 2.8 |
| VAE baseline | 1 pass | 67.01 | 1.810 | 0.02 |

\* fp32, batches of 500, one 10 GB A100 MIG slice on Wulver.

Data-scale sweep, ratio FID(50 steps) / FID(ancestral, 1000 steps):

| Sampler | 10% (6k) | 25% (15k) | 50% (30k) | 100% (60k) |
|---|---|---|---|---|
| Ancestral | 1.267 | 1.249 | 1.265 | 1.216 |
| DDIM | 1.448 | 1.505 | 1.525 | 1.465 |

<p align="center">
  <img src="results/fig_fid_vs_steps.png" width="560"><br>
  <img src="results/fig_sweep_fid_vs_data.png" width="820">
</p>

### Main findings

- **The claim fails.** With 50 steps the FID is 22% (ancestral) and 46% (DDIM) worse than with 1000 steps, and the same happens at every training-set size.
- **250 steps is enough.** The ancestral sampler stays within 10% down to 250 steps (ratio 1.06), so we can sample about 4× faster without a measurable loss. Quality drops from 100 steps on and clearly at 10 steps.
- **The DDPM beats the VAE** even at 50 steps (45.0 and 54.2 vs. 67.0).
- **Training-set size barely matters** at our training budget: the models trained on 6k and on 60k images give almost the same FID.
- **For our model, the ancestral sampler needed x̂₀ clipping.** In our first run we used the unclipped update. Most samples came out completely black or white (FID around 330 at every step count), while DDIM worked fine on the same checkpoints. A diagnostic run showed that clipping the predicted clean image to [-1, 1] at every step, as the official DDPM code does, fixes it completely, and that numerical precision (bf16 vs. fp32) was not the cause:

| Run (100% model, ancestral sampler) | Precision | x̂₀ clipping | FID, 1000 steps | FID, 50 steps |
|---|---|---|---|---|
| First run | bf16 | no | 320.86 | 337.77 |
| Diagnostic 1 | fp32 | no | 345.63 | 326.51 |
| Diagnostic 2 | bf16 | yes | 36.23 | 45.53 |
| Final run | fp32 | yes | 37.03 | 45.02 |

<p align="center"><img src="report/figs/fig_clipping.png" width="820"></p>

The report discusses all of this in detail, including the comparison with the published DDIM results (replication anchor) and the limitations.

## Repository layout

```
README.md                  this file (claim at the top)
requirements.txt
src/                       our code
  unet.py                  U-Net noise predictor
  diffusion.py             forward process, training loss, ancestral (respaced) and DDIM samplers
  vae.py                   VAE baseline
  data.py                  Fashion-MNIST loading, padding, class-balanced subsets
  fid.py                   FID with pytorch-fid Inception-v3 features
  train_ddpm.py            train a DDPM on a fraction of the data
  train_vae.py             train the VAE baseline
  evaluate.py              sample every setting, compute FID, noise floor and timings
  common.py                device, seeds, mixed precision
experiments/
  collect.py               builds results/ (tables, figures, claim check)
  run_local.sh             main experiment on a single local GPU
  colab_quick_2h.ipynb     self-contained Colab notebook with the same settings
  wulver/                  Slurm job scripts and logs (see below)
results/                   every number and figure in the report, sample grids, per-run JSON
demo/demo.ipynb            executed, self-contained walkthrough of the model
report/                    LaTeX source, figures and PDF of the final report
```

## Settings

| | |
|---|---|
| U-Net | base width 32, channel multipliers (1,2,2), 2 residual blocks per level, self-attention at 8×8, dropout 0.1, 1.62M parameters |
| Diffusion | T = 1000, linear β from 1e-4 to 0.02, ε-prediction, L_simple |
| Training | 5,000 steps, batch size 128, Adam (lr 2e-4, 500 warm-up steps), gradient clipping 1.0, EMA 0.9995, seed 0, bf16 mixed precision |
| Sampling | ancestral with respacing (σ² = β̃, x̂₀ clipped) and DDIM (η = 0), 1000/250/100/50/10 steps, fp32 |
| VAE | conv encoder/decoder, 32-dim latent, decoder variance σ² ∈ {0.03, 0.1, 0.3} chosen on held-out training images, 5,000 steps |
| FID | pytorch-fid Inception-v3, 2,000 generated images vs. the 10,000 test images, one seed; noise floor 7.96 |
| Data sweep | 10/25/50/100% of the training set, class-balanced, fixed seed; only the fraction changes |

The DDPM paper trains a 35.7M-parameter model for 800k steps. Ours is much smaller because of our compute budget, so our absolute FIDs cannot be compared with the paper's. The claim compares samplers within the same trained model, so it is still a fair test.

## How to run

### On Wulver (what we used)

From the repository root, on a login node:

```bash
# one-time setup: conda env, Fashion-MNIST and Inception weights (compute nodes may not have internet)
bash experiments/wulver/prep_login_node.sh

# set --account / --qos / --gres in the .sbatch files to your own course allocation, then:
W=experiments/wulver
JOB=$(sbatch --parsable $W/sweep_quick.sbatch)                    # 8 jobs: DDPM and VAE at 10/25/50/100%
FP=$(sbatch --parsable -d afterok:$JOB $W/resample_fp32.sbatch)   # final sampling of the 4 DDPMs
sbatch --parsable $W/diagnose.sbatch                              # optional: clipping / precision diagnostic
sbatch -d afterok:$FP $W/demo.sbatch                              # builds results/ and runs the demo notebook

squeue -u $USER                                                   # monitor
```

| Script | What it does | Our job ID |
|---|---|---|
| `sweep_quick.sbatch` | Array of 8 jobs, one per data size × model. Jobs 0–3 train a DDPM and sample all 10 settings; jobs 4–7 train three VAEs and evaluate them. | 1778101 |
| `resample_fp32.sbatch` | Re-samples the 4 trained DDPMs with the corrected (clipped) sampler, no retraining. Keeps the first results as `results_bf16.json`. | 1778273 |
| `diagnose.sbatch` | Ancestral sampler on the 100% model with (fp32, no clipping) and (bf16, clipping). | 1778274 |
| `demo.sbatch` | Runs `collect.py` and executes `demo/demo.ipynb`. | 1778102, 1778275 |

All logs are in `experiments/wulver/logs/`. The `sweep_1778101_*` logs are from the first run (before the clipping fix), and `fp32_1778273_*` and `diag_1778274_*` are from the final sampling and the diagnostic.

### On Colab or a local GPU

All results in this repository come from the Wulver runs above. The same experiment can also be run elsewhere:

- **Colab:** open `experiments/colab_quick_2h.ipynb` with a GPU runtime and run all cells. It writes the code, trains, evaluates and downloads a results zip, and resumes from Google Drive after a disconnect.
- **Local GPU:**
  ```bash
  pip install -r requirements.txt
  bash experiments/run_local.sh            # main experiment (100% data), writes results/
  ```

Training scripts skip work that is already done and `evaluate.py --resume` skips finished settings, so interrupted runs can be restarted.

### Demo

`demo/demo.ipynb` is executed and saved with all outputs, so it can be read directly on GitHub. To run it yourself, open it in Jupyter or Colab (or submit `experiments/wulver/demo.sbatch`). It uses `results/ddpm_main.pt` (the 100% model) and trains a small model in a few minutes if the checkpoint is missing. It covers:

1. the data and preprocessing
2. the U-Net's inputs and outputs
3. one training step (noisy input, true and predicted noise, loss)
4. the noise schedule
5. step-by-step generation, from pure noise to a garment
6. both samplers at 1000/250/50/10 steps
7. the clipping problem, side by side
8. the VAE baseline
9. samples from the models trained on 10/25/50/100% of the data
10. timing for every step count
11. the final result tables and claim check

## Team

| Member | GitHub |
|---|---|
| Sandeep Chowdary Kotapati | [@sanchoksc](https://github.com/sanchoksc) |
| Sukesh Reddy Rayalacheruvu | [@2707sukesh](https://github.com/2707sukesh) |

## References

- J. Ho, A. Jain, P. Abbeel. Denoising Diffusion Probabilistic Models. NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- J. Song, C. Meng, S. Ermon. Denoising Diffusion Implicit Models. ICLR 2021. [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
- A. Nichol, P. Dhariwal. Improved Denoising Diffusion Probabilistic Models. ICML 2021. [arXiv:2102.09672](https://arxiv.org/abs/2102.09672)
- D. P. Kingma, M. Welling. Auto-Encoding Variational Bayes. ICLR 2014. [arXiv:1312.6114](https://arxiv.org/abs/1312.6114)
- M. Heusel et al. GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID). NeurIPS 2017. [arXiv:1706.08500](https://arxiv.org/abs/1706.08500)
- H. Xiao, K. Rasul, R. Vollgraf. Fashion-MNIST. 2017. [arXiv:1708.07747](https://arxiv.org/abs/1708.07747)
