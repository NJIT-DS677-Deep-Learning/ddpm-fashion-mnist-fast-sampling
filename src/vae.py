"""Convolutional VAE baseline (Kingma & Welling, 2014) for 32x32 single-channel images.

Decoder output is in [-1, 1] (tanh) to match the DDPM data range. Trained on the
negative ELBO with a Gaussian likelihood (MSE reconstruction term) and a KL term.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    def __init__(self, z_dim=32, ch=64):
        super().__init__()
        self.z_dim = z_dim
        self.enc = nn.Sequential(
            nn.Conv2d(1, ch, 4, 2, 1), nn.BatchNorm2d(ch), nn.LeakyReLU(0.2),          # 16
            nn.Conv2d(ch, ch * 2, 4, 2, 1), nn.BatchNorm2d(ch * 2), nn.LeakyReLU(0.2),  # 8
            nn.Conv2d(ch * 2, ch * 4, 4, 2, 1), nn.BatchNorm2d(ch * 4), nn.LeakyReLU(0.2),  # 4
            nn.Flatten(),
        )
        self.mu = nn.Linear(ch * 4 * 16, z_dim)
        self.logvar = nn.Linear(ch * 4 * 16, z_dim)
        self.fc = nn.Linear(z_dim, ch * 4 * 16)
        self.ch = ch
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(ch * 4, ch * 2, 4, 2, 1), nn.BatchNorm2d(ch * 2), nn.ReLU(),  # 8
            nn.ConvTranspose2d(ch * 2, ch, 4, 2, 1), nn.BatchNorm2d(ch), nn.ReLU(),          # 16
            nn.ConvTranspose2d(ch, ch, 4, 2, 1), nn.BatchNorm2d(ch), nn.ReLU(),              # 32
            nn.Conv2d(ch, 1, 3, padding=1), nn.Tanh(),
        )

    def decode(self, z):
        return self.dec(self.fc(z).view(-1, self.ch * 4, 4, 4))

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h).clamp(-10, 10)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar

    def loss(self, x, beta=1.0, sigma2=0.1):
        """Negative ELBO per image. sigma2 is the fixed decoder variance of the Gaussian
        likelihood; it sets the balance between sharpness and the KL term."""
        recon, mu, logvar = self(x)
        rec = F.mse_loss(recon, x, reduction="none").flatten(1).sum(1) / (2 * sigma2)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)
        return (rec + beta * kl).mean(), rec.mean().item(), kl.mean().item()

    @torch.no_grad()
    def sample(self, n, device, generator=None):
        z = torch.randn(n, self.z_dim, device=device, generator=generator)
        return self.decode(z).clamp(-1, 1)
