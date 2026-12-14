"""Fashion-MNIST loading. Same data as zalando-datasets/fashion_mnist on Hugging Face
(60k train / 10k test, 28x28 grayscale), fetched through torchvision.

Images are scaled to [-1, 1] and padded 28 -> 32 with the background value (-1).
The data-scale sweep uses a fixed, class-stratified subset chosen with a fixed seed,
so every model trained on fraction f sees exactly the same images.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets


def load_split(root, train):
    ds = datasets.FashionMNIST(root, train=train, download=True)
    x = ds.data.float().div(255).mul(2).sub(1).unsqueeze(1)  # [-1, 1], N x 1 x 28 x 28
    return x, ds.targets.clone()


def pad32(x):
    return F.pad(x, (2, 2, 2, 2), value=-1.0)


def crop28(x):
    return x[..., 2:30, 2:30]


def subset_indices(labels, fraction, seed=0):
    """Class-stratified subset of size round(fraction * N)."""
    if fraction >= 1.0:
        return np.arange(len(labels))
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    idx = []
    for c in np.unique(labels):
        ci = np.where(labels == c)[0]
        idx.append(rng.choice(ci, int(round(fraction * len(ci))), replace=False))
    return np.sort(np.concatenate(idx))


def train_tensor(root, fraction, seed=0):
    x, y = load_split(root, train=True)
    idx = subset_indices(y.numpy(), fraction, seed)
    return pad32(x[idx])


class InfiniteLoader:
    """Random minibatches from an in-memory tensor (the whole dataset fits on the GPU)."""

    def __init__(self, x, batch, device, seed=0):
        self.x = x.to(device)
        self.batch = batch
        self.g = torch.Generator(device="cpu").manual_seed(seed)

    def __iter__(self):
        return self

    def __next__(self):
        i = torch.randint(0, len(self.x), (self.batch,), generator=self.g)
        x = self.x[i.to(self.x.device)]
        # no augmentation: the data-scale sweep should vary only the amount of data
        return x
