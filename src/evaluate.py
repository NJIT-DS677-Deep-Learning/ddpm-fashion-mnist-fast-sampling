"""Sample from a trained DDPM (and VAE checkpoints) and compute FID.

For one run directory this produces results.json with, for every
(sampler, steps, seed): FID vs. the 10k Fashion-MNIST test set, wall-clock
seconds per image, and a 64-image sample grid. It also records two reference
FIDs that make the numbers interpretable:
  * noise_floor: FID between n real *training* images and the test set
    (the best FID any generator could hope for at this sample size);
  * for each VAE: FID vs test, and FID vs a held-out real *training* reference,
    which is what we use to pick the VAE's decoder variance (so the test set is
    never used for model selection).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(__file__))
from common import amp_dtype, env_info, get_device, save_json  # noqa: E402
from data import crop28, load_split  # noqa: E402
from diffusion import Diffusion  # noqa: E402
from fid import FID  # noqa: E402
from unet import UNet  # noqa: E402
from vae import VAE  # noqa: E402


class Progress:
    """Tracks sampling speed (seconds per image per network evaluation) to print ETAs."""

    def __init__(self, total_work):
        self.total_work = total_work  # sum over remaining configs of n_images * steps
        self.done_work = 0.0
        self.rate = None  # seconds per (image * step)
        self.t_start = time.time()

    def update(self, work, seconds):
        self.done_work += work
        r = seconds / max(work, 1)
        self.rate = r if self.rate is None else 0.7 * self.rate + 0.3 * r

    def remaining_min(self):
        if self.rate is None:
            return float("nan")
        return (self.total_work - self.done_work) * self.rate / 60


def generate(fn, n, batch, seed, dev, adt=None, label="", steps=1, prog=None):
    """Generate n images in batches; returns (N x 1 x 28 x 28 cpu tensor, seconds per image).
    Prints one progress line per batch with the ETA for this setting and for the whole cell."""
    g = torch.Generator(device=dev).manual_seed(seed)
    out, t_total = [], 0.0
    nb = (n + batch - 1) // batch
    for bi, i in enumerate(range(0, n, batch), 1):
        b = min(batch, n - i)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast(dev.type, dtype=adt or torch.float32, enabled=adt is not None):
            x = fn(b, g).float()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        t_total += dt
        out.append(crop28(x).cpu())
        if prog is not None and label:
            prog.update(b * steps, dt)
            eta_cfg = t_total / (i + b) * (n - i - b) / 60
            print(f"  {label}: batch {bi}/{nb} | {t_total/60:5.1f} min so far | this setting ~{eta_cfg:5.1f} min left"
                  f" | whole cell ~{prog.remaining_min():6.1f} min left", flush=True)
    return torch.cat(out), t_total / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir containing ddpm.pt and vae_*.pt")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--n", type=int, default=5000, help="generated images per FID")
    ap.add_argument("--steps", type=int, nargs="+", default=[1000, 250, 100, 50, 10])
    ap.add_argument("--samplers", nargs="+", default=["ddpm", "ddim"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--extra_seeds", type=int, nargs="*", default=[],
                    help="additional sampling seeds, evaluated only at --extra_steps")
    ap.add_argument("--extra_steps", type=int, nargs="*", default=[1000, 50])
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--skip_vae", action="store_true")
    ap.add_argument("--skip_ddpm", action="store_true", help="evaluate only the VAE checkpoints (VAE-only batch job)")
    ap.add_argument("--out_name", default="results.json", help="results file name inside --run")
    ap.add_argument("--samples_dir", default="samples", help="sample-grid folder name inside --run")
    ap.add_argument("--skip", nargs="*", default=[], help="sampler:steps pairs to skip, e.g. ddim:1000")
    ap.add_argument("--resume", action="store_true", help="skip configurations already in results.json")
    ap.add_argument("--no_clip", action="store_true",
                    help="DDPM ancestral without x0 clipping (default: clip, as in the official DDPM code)")
    ap.add_argument("--fp32", action="store_true", help="sample in fp32 instead of bf16/fp16 autocast")
    args = ap.parse_args()

    dev = get_device()
    adt = None if args.fp32 else amp_dtype(dev)
    os.makedirs(os.path.join(args.run, args.samples_dir), exist_ok=True)
    fid = FID(dev)
    x_test, _ = load_split(args.data_root, train=False)
    x_train, _ = load_split(args.data_root, train=True)
    ref_test = fid.stats(fid.features(x_test))
    perm = np.random.RandomState(123).permutation(len(x_train))
    n_ref = min(args.n, 10000)
    floor = fid.distance(fid.stats(fid.features(x_train[perm[:n_ref]])), ref_test)
    ref_train = fid.stats(fid.features(x_train[perm[-10000:]]))  # held-out train reference for VAE selection
    res = {"run": args.run, "n": args.n, "noise_floor_fid": floor, "env": env_info(), "ddpm": [], "vae": [],
           "sampling_precision": str(adt) if adt else "fp32",
           "ddpm_x0_clipping": not args.no_clip}
    print(f"noise floor (n={n_ref} real train vs test): {floor:.3f}", flush=True)
    out_json = os.path.join(args.run, args.out_name)
    if args.resume and os.path.exists(out_json):
        with open(out_json) as f:
            old = json.load(f)
        res["ddpm"], res["vae"] = old.get("ddpm", []), old.get("vae", [])
        print(f"resuming: {len(res['ddpm'])} DDPM and {len(res['vae'])} VAE results already done", flush=True)

    if args.skip_ddpm:
        args.samplers = []
        diff = Diffusion(device=dev)
    else:
        ck = torch.load(os.path.join(args.run, "ddpm.pt"), map_location=dev)
        model = UNet(**ck["model_cfg"]).to(dev).eval()
        model.load_state_dict(ck["ema"])
        diff = Diffusion(T=ck["T"], device=dev)
        res["ddpm_train_args"] = ck["args"]

    jobs = [(s, k, seed) for seed in args.seeds for s in args.samplers for k in args.steps]
    jobs += [(s, k, seed) for seed in args.extra_seeds for s in args.samplers for k in args.extra_steps]
    done = {(r["sampler"], r["steps"], r["seed"]) for r in res["ddpm"]}
    skip = {tuple(x.split(":")) for x in args.skip}
    jobs = [j for j in jobs if (j[0], str(j[1])) not in skip and j not in done]
    prog = Progress(sum(args.n * len(diff.timesteps(k)) for _, k, _ in jobs))
    print(f"{len(jobs)} DDPM settings to sample ({len(done)} already done): "
          + ", ".join(f"{s}-{k}(seed {sd})" for s, k, sd in jobs), flush=True)
    for ji, (sampler, steps, seed) in enumerate(jobs, 1):
        print(f"[{ji}/{len(jobs)}] sampling {args.n} images: {sampler}, {steps} steps, seed {seed}", flush=True)
        fn = lambda b, g, s=sampler, k=steps: diff.sample(s, model, (b, 1, 32, 32), k, generator=g, clip=not args.no_clip)
        imgs, spi = generate(fn, args.n, args.batch, seed, dev, adt=adt,
                             label=f"{sampler}-{steps}", steps=len(diff.timesteps(steps)), prog=prog)
        f = fid.distance(fid.stats(fid.features(imgs)), ref_test)
        save_image((imgs[:64] + 1) / 2, os.path.join(args.run, args.samples_dir, f"{sampler}_{steps}_s{seed}.png"), nrow=8)
        res["ddpm"].append({"sampler": sampler, "steps": steps, "seed": seed, "fid": f, "sec_per_img": spi})
        print(f"{sampler:5s} steps={steps:5d} seed={seed} FID={f:8.3f}  {spi*1e3:.2f} ms/img", flush=True)
        save_json(res, out_json)  # save as we go, so a killed job keeps its results

    if not args.skip_vae:
        for p in sorted(glob.glob(os.path.join(args.run, "vae_*.pt"))):
            vk = torch.load(p, map_location=dev)
            vae = VAE(z_dim=vk["z_dim"]).to(dev).eval()
            vae.load_state_dict(vk["state"])
            for seed in args.seeds + args.extra_seeds:
                if any(v["name"] == os.path.basename(p)[:-3] and v["seed"] == seed for v in res["vae"]):
                    continue
                imgs, spi = generate(lambda b, g: vae.sample(b, dev, generator=g), args.n, args.batch, seed, dev)
                feats = fid.stats(fid.features(imgs))
                f_test, f_sel = fid.distance(feats, ref_test), fid.distance(feats, ref_train)
                name = os.path.basename(p)[:-3]
                save_image((imgs[:64] + 1) / 2, os.path.join(args.run, args.samples_dir, f"{name}_s{seed}.png"), nrow=8)
                res["vae"].append({"name": name, "sigma2": vk["args"]["sigma2"], "seed": seed,
                                   "fid": f_test, "fid_train_ref": f_sel, "sec_per_img": spi})
                print(f"{name} seed={seed} FID={f_test:.3f} (train-ref {f_sel:.3f}) {spi*1e3:.3f} ms/img", flush=True)
                save_json(res, out_json)
    save_json(res, out_json)
    print("wrote", out_json)


if __name__ == "__main__":
    main()
