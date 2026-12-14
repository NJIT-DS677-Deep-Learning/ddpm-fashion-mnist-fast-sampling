"""Train the VAE baseline on a fraction of Fashion-MNIST (same data subset as the DDPM).

Example:  python src/train_vae.py --frac 1.0 --sigma2 0.1 --out runs/frac1.0
"""
import argparse
import csv
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import env_info, get_device, save_json, set_seed  # noqa: E402
from data import InfiniteLoader, train_tensor  # noqa: E402
from vae import VAE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--train_steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--z_dim", type=int, default=32)
    ap.add_argument("--sigma2", type=float, default=0.1, help="fixed decoder variance")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = get_device()
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(os.path.join(args.out, f"vae_s{args.sigma2:g}.pt")) and not args.force:
        print("VAE checkpoint exists - skipping (use --force to retrain)")
        return
    x = train_tensor(args.data_root, args.frac, seed=0)
    loader = InfiniteLoader(x, args.batch, dev, seed=args.seed)
    model = VAE(z_dim=args.z_dim).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.train_steps)
    tag = f"vae_s{args.sigma2:g}"
    log = open(os.path.join(args.out, f"{tag}_train_log.csv"), "w", newline="")
    w = csv.writer(log)
    w.writerow(["step", "loss", "rec", "kl"])
    t0 = time.time()
    model.train()
    for step in range(1, args.train_steps + 1):
        loss, rec, kl = model.loss(next(loader), sigma2=args.sigma2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0:
            w.writerow([step, loss.item(), rec, kl])
            print(f"[{tag}] step {step} loss {loss.item():.1f} rec {rec:.1f} kl {kl:.1f}", flush=True)
    model.eval()
    torch.save({"state": model.state_dict(), "z_dim": args.z_dim, "args": vars(args)},
               os.path.join(args.out, f"{tag}.pt"))
    save_json({"model": "vae", "frac": args.frac, "sigma2": args.sigma2, "n_train": len(x),
               "params": sum(p.numel() for p in model.parameters()),
               "train_time_s": time.time() - t0, "args": vars(args), "env": env_info()},
              os.path.join(args.out, f"{tag}_train.json"))


if __name__ == "__main__":
    main()
