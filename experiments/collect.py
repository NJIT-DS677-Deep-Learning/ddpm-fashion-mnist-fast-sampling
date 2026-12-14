"""Collect results.json files into tables, figures and a claim verdict.

Usage:  python experiments/collect.py --main runs/main --sweep runs/sweep_frac*
Writes everything to results/ (small files only; checkpoints stay out of git).
"""
import argparse
import glob
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter  # noqa: E402


def tidy(ax):
    """Plain numbers on log axes, no minor-tick labels."""
    ax.xaxis.set_minor_formatter(NullFormatter())
    for axis in (ax.yaxis,):
        axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(NullFormatter())

OUT = "results"
SAMPLER_NAME = {"ddpm": "DDPM ancestral (respaced)", "ddim": "DDIM (eta=0)"}
COLORS = {"ddpm": "#2a6fdb", "ddim": "#e0702a", "vae": "#5a5a5a"}


def load(run):
    """results.json (DDPM + VAE), merged with results_vae.json when the VAE was evaluated
    in its own batch job."""
    with open(os.path.join(run, "results.json")) as f:
        r = json.load(f)
    pv = os.path.join(run, "results_vae.json")
    if os.path.exists(pv):
        with open(pv) as f:
            rv = json.load(f)
        seen = {(v["name"], v["seed"]) for v in r["vae"]}
        r["vae"] += [v for v in rv.get("vae", []) if (v["name"], v["seed"]) not in seen]
    return r


def fid_stats(rows, sampler, steps):
    v = [r["fid"] for r in rows if r["sampler"] == sampler and r["steps"] == steps]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (np.nan, np.nan, 0)


def best_vae(r):
    """VAE decoder variance chosen by FID vs a held-out *training* reference (not test)."""
    if not r["vae"]:
        return None
    names = sorted({v["name"] for v in r["vae"]})
    sel = {n: np.mean([v["fid_train_ref"] for v in r["vae"] if v["name"] == n]) for n in names}
    name = min(sel, key=sel.get)
    rows = [v for v in r["vae"] if v["name"] == name]
    return {"name": name, "sigma2": rows[0]["sigma2"], "fid": float(np.mean([v["fid"] for v in rows])),
            "fid_std": float(np.std([v["fid"] for v in rows])), "n_seeds": len(rows),
            "sec_per_img": float(np.mean([v["sec_per_img"] for v in rows])),
            "all": {n: float(np.mean([v["fid"] for v in r["vae"] if v["name"] == n])) for n in names},
            "all_train_ref": {n: float(s) for n, s in sel.items()}}


def main_section(run, lines):
    r = load(run)
    steps = sorted({x["steps"] for x in r["ddpm"]}, reverse=True)
    samplers = [s for s in ["ddpm", "ddim"] if any(x["sampler"] == s for x in r["ddpm"])]
    vae = best_vae(r)
    ref, ref_sd, ref_n = fid_stats(r["ddpm"], "ddpm", 1000)
    verdict = {"noise_floor_fid": r["noise_floor_fid"], "n": r["n"], "reference_fid_ddpm1000": ref,
               "reference_fid_ddpm1000_std": ref_sd, "vae": vae, "samplers": {}}

    lines += ["## Main experiment (100% data)", "",
              f"Generated images per FID: {r['n']}. Reference: 10k Fashion-MNIST test images. "
              f"Noise floor (real train vs test, same n): **{r['noise_floor_fid']:.2f}**. "
              f"Sampling precision: {r.get('sampling_precision', 'fp32')}.", "",
              "| Sampler | Steps | FID (mean ± sd over seeds) | Seeds | ms / image | FID / FID(DDPM-1000) |",
              "|---|---|---|---|---|---|"]
    for s in samplers:
        verdict["samplers"][s] = {}
        for k in steps:
            m, sd, n = fid_stats(r["ddpm"], s, k)
            if n == 0:
                continue
            ms = np.mean([x["sec_per_img"] for x in r["ddpm"] if x["sampler"] == s and x["steps"] == k]) * 1e3
            ratio = m / ref
            verdict["samplers"][s][k] = {"fid": m, "sd": sd, "n_seeds": n, "ms_per_img": ms, "ratio_vs_ddpm1000": ratio}
            lines.append(f"| {SAMPLER_NAME[s]} | {k} | {m:.2f} ± {sd:.2f} | {n} | {ms:.2f} | {ratio:.3f} |")
    if vae:
        lines.append(f"| VAE baseline (sigma2={vae['sigma2']:g}) | 1 (single pass) | {vae['fid']:.2f} ± {vae['fid_std']:.2f} | "
                     f"{vae['n_seeds']} | {vae['sec_per_img']*1e3:.3f} | {vae['fid']/ref:.3f} |")
        lines += ["", "VAE decoder-variance tuning (selected by FID vs held-out *train* images; test FID shown for transparency):", "",
                  "| VAE | FID vs held-out train | FID vs test |", "|---|---|---|"]
        for n in vae["all"]:
            lines.append(f"| {n} | {vae['all_train_ref'][n]:.2f} | {vae['all'][n]:.2f} |")

    lines += ["", "### Claim check (pre-specified: 50-step FID within 10% of 1000-step DDPM FID, and better than the VAE)", ""]
    for s in samplers:
        c = verdict["samplers"][s].get(50)
        if not c:
            continue
        holds = c["ratio_vs_ddpm1000"] <= 1.10
        beats = vae is not None and c["fid"] < vae["fid"]
        c["claim_within_10pct"] = bool(holds)
        c["beats_vae"] = bool(beats)
        lines.append(f"- {SAMPLER_NAME[s]}, 50 steps: FID {c['fid']:.2f} vs {ref:.2f} at 1000 steps "
                     f"(ratio {c['ratio_vs_ddpm1000']:.3f}) -> within 10%: **{'YES' if holds else 'NO'}**; "
                     f"better than VAE: **{'YES' if beats else 'NO'}**")
    # gap judged against variation
    lines.append(f"- 10% of the 1000-step FID is {0.1*ref:.2f} FID points; seed sd at 1000 steps is {ref_sd:.2f} "
                 f"(n={ref_n}); noise floor is {r['noise_floor_fid']:.2f}.")
    lines.append("")

    # figure 1: FID vs steps
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for s in samplers:
        ks = [k for k in steps if k in verdict["samplers"][s]]
        ms = [verdict["samplers"][s][k]["fid"] for k in ks]
        sds = [verdict["samplers"][s][k]["sd"] for k in ks]
        ax.errorbar(ks, ms, yerr=sds, marker="o", color=COLORS[s], label=SAMPLER_NAME[s], capsize=3)
    ax.axhspan(ref, ref * 1.10, color=COLORS["ddpm"], alpha=0.12, label="within 10% of DDPM-1000")
    if vae:
        ax.axhline(vae["fid"], color=COLORS["vae"], ls="--", label=f"VAE baseline ({vae['fid']:.1f})")
    ax.axhline(r["noise_floor_fid"], color="k", ls=":", lw=1, label=f"noise floor ({r['noise_floor_fid']:.1f})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(steps); ax.set_xticklabels([str(k) for k in steps])
    ax.set_xlabel("sampling steps"); ax.set_ylabel("FID vs test set (lower is better)")
    tidy(ax)
    ax.set_title("Fashion-MNIST: FID vs number of sampling steps")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_fid_vs_steps.png"), dpi=200); plt.close(fig)

    # figure 2: quality vs speed
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for s in samplers:
        ks = [k for k in steps if k in verdict["samplers"][s]]
        xs = [verdict["samplers"][s][k]["ms_per_img"] for k in ks]
        ys = [verdict["samplers"][s][k]["fid"] for k in ks]
        ax.plot(xs, ys, marker="o", color=COLORS[s], label=SAMPLER_NAME[s])
        for k, xx, yy in zip(ks, xs, ys):
            ax.annotate(str(k), (xx, yy), textcoords="offset points", xytext=(4, 4), fontsize=7)
    if vae:
        ax.scatter([vae["sec_per_img"] * 1e3], [vae["fid"]], color=COLORS["vae"], marker="s", zorder=3, label="VAE baseline")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("generation time per image (ms, batched)"); ax.set_ylabel("FID")
    tidy(ax); ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_title("Quality vs generation time"); ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_fid_vs_time.png"), dpi=200); plt.close(fig)

    # sample grids
    d = os.path.join(OUT, "samples_main"); os.makedirs(d, exist_ok=True)
    for p in glob.glob(os.path.join(run, "samples", "*_s0.png")):
        shutil.copy(p, d)
    for p in glob.glob(os.path.join(run, "*.json")) + glob.glob(os.path.join(run, "*train_log.csv")):
        shutil.copy(p, os.path.join(OUT, "main_" + os.path.basename(p)))
    return verdict


def sweep_section(runs, lines):
    rows = []
    for run in runs:
        r = load(run)
        frac = r["ddpm_train_args"]["frac"]
        vae = best_vae(r)
        for x in r["ddpm"]:
            rows.append({"frac": frac, **x, "noise_floor": r["noise_floor_fid"], "n": r["n"]})
        if vae:
            rows.append({"frac": frac, "sampler": "vae", "steps": 1, "seed": 0, "fid": vae["fid"],
                         "sec_per_img": vae["sec_per_img"], "noise_floor": r["noise_floor_fid"], "n": r["n"],
                         "vae_sigma2": vae["sigma2"]})
        d = os.path.join(OUT, f"sweep_frac{frac:g}"); os.makedirs(d, exist_ok=True)
        for p in glob.glob(os.path.join(run, "samples", "*_s0.png")) + glob.glob(os.path.join(run, "*.json")) \
                + glob.glob(os.path.join(run, "*train_log.csv")):
            shutil.copy(p, d)
    if not rows:
        return None
    fracs = sorted({r["frac"] for r in rows})
    steps = sorted({r["steps"] for r in rows if r["sampler"] != "vae"}, reverse=True)
    samplers = [s for s in ["ddpm", "ddim"] if any(r["sampler"] == s for r in rows)]
    get = lambda s, k, f: next((r["fid"] for r in rows if r["sampler"] == s and r["steps"] == k and r["frac"] == f and r["seed"] == 0), np.nan)
    lines += ["## Perturbation study: data-scale sweep", "",
              f"Generated images per FID: {rows[0]['n']}, one sampling seed per cell. Trained and evaluated "
              "(batch array job, one task per fraction) or on a single GPU (see each run's env in results.json).", ""]
    hdr = "| Sampler | Steps | " + " | ".join(f"{int(f*100)}% data" for f in fracs) + " |"
    lines += [hdr, "|---|---|" + "---|" * len(fracs)]
    out = {"fracs": fracs, "table": {}}
    for s in samplers:
        for k in steps:
            vals = [get(s, k, f) for f in fracs]
            if all(np.isnan(v) for v in vals):
                continue
            out["table"][f"{s}_{k}"] = vals
            lines.append(f"| {SAMPLER_NAME[s]} | {k} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    vv = [get("vae", 1, f) for f in fracs]
    out["table"]["vae"] = vv
    lines.append("| VAE baseline | 1 | " + " | ".join(f"{v:.2f}" for v in vv) + " |")
    nf = [next(r["noise_floor"] for r in rows if r["frac"] == f) for f in fracs]
    lines.append("| (noise floor) | – | " + " | ".join(f"{v:.2f}" for v in nf) + " |")
    lines += ["", "Ratio FID(50 steps) / FID(DDPM 1000 steps) at each data fraction:", ""]
    lines += ["| Sampler | " + " | ".join(f"{int(f*100)}%" for f in fracs) + " |", "|---|" + "---|" * len(fracs)]
    for s in samplers:
        rat = [get(s, 50, f) / get("ddpm", 1000, f) for f in fracs]
        out["table"][f"ratio_{s}_50"] = rat
        lines.append(f"| {SAMPLER_NAME[s]} | " + " | ".join(f"{v:.3f}" for v in rat) + " |")
    lines.append("")

    fig, axes = plt.subplots(1, len(samplers), figsize=(5.2 * len(samplers), 4.0), sharey=True, squeeze=False)
    cmap = plt.get_cmap("viridis")
    for ax, s in zip(axes[0], samplers):
        for i, k in enumerate(steps):
            if f"{s}_{k}" not in out["table"]:
                continue
            ax.plot([f * 100 for f in fracs], [get(s, k, f) for f in fracs], marker="o",
                    color=cmap(i / max(1, len(steps) - 1)), label=f"{k} steps")
        ax.plot([f * 100 for f in fracs], vv, ls="--", marker="s", color=COLORS["vae"], label="VAE baseline")
        ax.plot([f * 100 for f in fracs], nf, ls=":", color="k", lw=1, label="noise floor")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([f * 100 for f in fracs]); ax.set_xticklabels([f"{int(f*100)}%" for f in fracs])
        ax.set_xlabel("fraction of Fashion-MNIST training set"); ax.set_title(SAMPLER_NAME[s])
        ax.grid(alpha=0.3, which="both")
        tidy(ax)
    axes[0][0].set_ylabel("FID vs test set")
    axes[0][-1].legend(fontsize=7)
    fig.suptitle("Data-scale sweep: FID vs training-set size")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_sweep_fid_vs_data.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for s in samplers:
        ax.plot([f * 100 for f in fracs], out["table"][f"ratio_{s}_50"], marker="o", color=COLORS[s], label=SAMPLER_NAME[s])
    ax.axhline(1.10, color="r", ls="--", lw=1, label="claim threshold (1.10)")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xscale("log"); ax.set_xticks([f * 100 for f in fracs]); ax.set_xticklabels([f"{int(f*100)}%" for f in fracs])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("fraction of training set"); ax.set_ylabel("FID(50 steps) / FID(DDPM 1000 steps)")
    ax.set_title("Does the 50-step claim survive less data?"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_sweep_ratio.png"), dpi=200); plt.close(fig)
    with open(os.path.join(OUT, "sweep_rows.json"), "w") as f:
        json.dump(rows, f, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default=None)
    ap.add_argument("--sweep", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    lines = ["# Results (generated by experiments/collect.py)", ""]
    summary = {}
    if a.main:
        summary["main"] = main_section(a.main, lines)
    if a.sweep:
        summary["sweep"] = sweep_section(sorted(a.sweep), lines)
    with open(os.path.join(OUT, "RESULTS.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
