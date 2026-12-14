"""FID (Heusel et al., 2017) with the standard pytorch-fid InceptionV3 (pool3, 2048-d).

Grayscale 28x28 images are repeated to 3 channels and resized to 299x299 inside the
network (pytorch-fid's resize_input=True). FID on Fashion-MNIST is therefore not
comparable to CIFAR-10 FIDs in absolute terms; we only compare FIDs to each other,
always against the same reference set and with the same number of samples.
"""
import numpy as np
import torch
from scipy import linalg
from pytorch_fid.inception import InceptionV3


class FID:
    def __init__(self, device, batch=250):
        self.device = device
        self.batch = batch
        self.net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()

    @torch.no_grad()
    def features(self, x):
        """x: N x 1 x 28 x 28 in [-1, 1] (any device). Returns N x 2048 float64 numpy."""
        out = []
        for i in range(0, len(x), self.batch):
            b = x[i:i + self.batch].to(self.device).float()
            b = ((b + 1) / 2).clamp(0, 1).repeat(1, 3, 1, 1)  # pytorch-fid expects [0,1]
            out.append(self.net(b)[0].squeeze(-1).squeeze(-1).double().cpu())
        return torch.cat(out).numpy()

    @staticmethod
    def stats(feats):
        return feats.mean(0), np.cov(feats, rowvar=False)

    @staticmethod
    def distance(s1, s2):
        mu1, c1 = s1
        mu2, c2 = s2
        diff = mu1 - mu2
        covmean = linalg.sqrtm(c1.dot(c2))  # works on old and new SciPy
        if not np.isfinite(covmean).all():
            off = np.eye(c1.shape[0]) * 1e-6
            covmean = linalg.sqrtm((c1 + off).dot(c2 + off))
        covmean = covmean.real
        return float(diff.dot(diff) + np.trace(c1) + np.trace(c2) - 2 * np.trace(covmean))
