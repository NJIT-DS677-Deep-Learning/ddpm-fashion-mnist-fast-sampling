"""Train a DDPM on a fraction of Fashion-MNIST.

Example:  python src/train_ddpm.py --frac 1.0 --out runs/frac1.0
Everything except --frac is held fixed across the data-scale sweep (architecture,
noise schedule, optimizer, number of training steps, batch size, seed).
"""
import argparse
import copy
import csv
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import amp_dtype, env_info, get_device, save_json, set_seed  # noqa: E402
from data import InfiniteLoader, train_tensor  # noqa: E402
from diffusion import Diffusion  # noqa: E402
from unet import UNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--train_steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = get_device()
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(os.path.join(args.out, "ddpm.pt")) and not args.force:
        print("ddpm.pt already exists in", args.out, "- skipping training (use --force to retrain)")
        return

    x = train_tensor(args.data_root, args.frac, seed=0)
    loader = InfiniteLoader(x, args.batch, dev, seed=args.seed)
    model_cfg = dict(ch=args.ch, ch_mult=(1, 2, 2), num_res=2, attn_res=(8,), dropout=0.1)
    model = UNet(**model_cfg).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    diff = Diffusion(T=args.T, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[ddpm] frac={args.frac} n_train={len(x)} params={n_params/1e6:.2f}M device={dev}", flush=True)

    adt = amp_dtype(dev)
    scaler = torch.amp.GradScaler("cuda", enabled=adt == torch.float16)  # loss scaling needed for fp16 only
    log = open(os.path.join(args.out, "train_log.csv"), "w", newline="")
    w = csv.writer(log)
    w.writerow(["step", "loss", "elapsed_s"])
    t0, run = time.time(), 0.0
    for step in range(1, args.train_steps + 1):
        x0 = next(loader)
        with torch.autocast(dev.type, dtype=adt or torch.float32, enabled=adt is not None):
            loss = diff.loss(model, x0)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # as in the DDPM code
        scaler.step(opt)
        scaler.update()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - args.ema)
        run += loss.item()
        if step % args.log_every == 0:
            el = time.time() - t0
            w.writerow([step, run / args.log_every, round(el, 1)])
            log.flush()
            print(f"step {step}/{args.train_steps} loss {run/args.log_every:.4f} {el/60:.1f} min", flush=True)
            run = 0.0
    train_time = time.time() - t0
    torch.save({"ema": ema.state_dict(), "model_cfg": model_cfg, "T": args.T, "args": vars(args)},
               os.path.join(args.out, "ddpm.pt"))
    save_json({"model": "ddpm", "frac": args.frac, "n_train": len(x), "params": n_params,
               "train_time_s": train_time, "precision": str(adt), "args": vars(args), "env": env_info()},
              os.path.join(args.out, "ddpm_train.json"))
    print(f"done in {train_time/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
