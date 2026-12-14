"""DDPM forward process, training loss, and three samplers.

* ddpm_sample(..., steps=1000): the original ancestral sampler of Ho et al. (2020).
* ddpm_sample(..., steps=S<1000): "timestep respacing" (Nichol & Dhariwal, 2021):
  the same trained model, run ancestrally on an evenly spaced subsequence of S
  timesteps, with betas recomputed so the marginals alpha_bar match.
* ddim_sample(..., steps=S): deterministic DDIM (Song et al., 2021, eta=0) on the
  same subsequence. No retraining in either case: every sampler uses one checkpoint.
"""
import numpy as np
import torch
import torch.nn.functional as F


class Diffusion:
    def __init__(self, T=1000, beta_1=1e-4, beta_T=0.02, schedule="linear", device="cpu"):
        self.T = T
        if schedule == "linear":  # the DDPM paper's schedule
            betas = np.linspace(beta_1, beta_T, T, dtype=np.float64)
        elif schedule == "cosine":  # Nichol & Dhariwal (2021), kept for reference only
            s = 0.008
            x = np.linspace(0, T, T + 1)
            ac = np.cos(((x / T) + s) / (1 + s) * np.pi / 2) ** 2
            betas = np.clip(1 - ac[1:] / ac[:-1], 0, 0.999)
        else:
            raise ValueError(schedule)
        self.betas_np = betas
        self.alpha_bar_np = np.cumprod(1.0 - betas)
        self.device = device
        self.sqrt_ab = torch.tensor(np.sqrt(self.alpha_bar_np), dtype=torch.float32, device=device)
        self.sqrt_1mab = torch.tensor(np.sqrt(1 - self.alpha_bar_np), dtype=torch.float32, device=device)

    # ---- training -------------------------------------------------------
    def q_sample(self, x0, t, noise):
        """Forward process: x_t = sqrt(abar_t) x0 + sqrt(1-abar_t) eps (closed form)."""
        return self.sqrt_ab[t][:, None, None, None] * x0 + self.sqrt_1mab[t][:, None, None, None] * noise

    def loss(self, model, x0):
        """L_simple from the DDPM paper: MSE between true and predicted noise."""
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t), noise)

    # ---- sampling -------------------------------------------------------
    def timesteps(self, steps):
        """Evenly spaced subsequence of {0..T-1} with `steps` elements, ending at T-1."""
        if steps >= self.T:
            return np.arange(self.T)
        return np.unique(np.round(np.linspace(0, self.T - 1, steps)).astype(int))

    @torch.no_grad()
    def ddpm_sample(self, model, shape, steps, generator=None, clip=True):
        """Ancestral sampling; with steps < T this is timestep respacing.
        clip=True follows the official DDPM implementation (Ho et al., `clip_denoised=True`):
        estimate x0 from the predicted noise, clip it to [-1, 1], then take the posterior mean
        q(x_{t-1} | x_t, x0). clip=False uses the equivalent unclipped epsilon form."""
        ts = self.timesteps(steps)
        ab = self.alpha_bar_np[ts]
        ab_prev = np.concatenate([[1.0], ab[:-1]])
        betas = 1 - ab / ab_prev  # respaced betas; equal to the original ones when steps == T
        post_var = betas * (1 - ab_prev) / (1 - ab)  # beta_tilde (posterior variance)
        coef_x0 = np.sqrt(ab_prev) * betas / (1 - ab)          # posterior mean coefficients
        coef_xt = np.sqrt(1 - betas) * (1 - ab_prev) / (1 - ab)
        x = torch.randn(shape, device=self.device, generator=generator)
        for i in reversed(range(len(ts))):
            t = torch.full((shape[0],), int(ts[i]), device=self.device, dtype=torch.long)
            eps = model(x, t).float()
            if clip:
                x0 = ((x - np.sqrt(1 - ab[i]) * eps) / np.sqrt(ab[i])).clamp(-1, 1)
                mean = coef_x0[i] * x0 + coef_xt[i] * x
            else:
                # posterior mean  mu = 1/sqrt(alpha) * (x - beta/sqrt(1-abar) * eps)
                mean = (x - betas[i] / np.sqrt(1 - ab[i]) * eps) / np.sqrt(1 - betas[i])
            if i > 0:
                # Ho et al. report sigma^2 = beta and sigma^2 = beta_tilde give similar results;
                # we use beta_tilde, which is what respacing implementations use.
                x = mean + np.sqrt(post_var[i]) * torch.randn(shape, device=self.device, generator=generator)
            else:
                x = mean
        return x.clamp(-1, 1)

    @torch.no_grad()
    def ddim_sample(self, model, shape, steps, generator=None, eta=0.0):
        ts = self.timesteps(steps)
        x = torch.randn(shape, device=self.device, generator=generator)
        for i in reversed(range(len(ts))):
            ab = self.alpha_bar_np[ts[i]]
            ab_prev = self.alpha_bar_np[ts[i - 1]] if i > 0 else 1.0
            t = torch.full((shape[0],), int(ts[i]), device=self.device, dtype=torch.long)
            eps = model(x, t).float()
            x0 = ((x - np.sqrt(1 - ab) * eps) / np.sqrt(ab)).clamp(-1, 1)
            eps = (x - np.sqrt(ab) * x0) / np.sqrt(1 - ab)  # re-derive eps after clipping x0
            sigma = eta * np.sqrt((1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev))
            x = np.sqrt(ab_prev) * x0 + np.sqrt(max(1 - ab_prev - sigma ** 2, 0.0)) * eps
            if eta > 0 and i > 0:
                x = x + sigma * torch.randn(shape, device=self.device, generator=generator)
        return x.clamp(-1, 1)

    def sample(self, sampler, model, shape, steps, generator=None, clip=True):
        if sampler == "ddpm":
            return self.ddpm_sample(model, shape, steps, generator, clip=clip)
        if sampler == "ddim":
            return self.ddim_sample(model, shape, steps, generator)
        raise ValueError(sampler)
