"""
Hypothetical Outcome Plot (HOP) of a 2D QoI (e.g. g(t, r)) from an EasyVVUQ campaign.

Each animation frame shows one ensemble member, so the viewer sees the spread
of outcomes as variation between frames instead of as a summary statistic.
  left   the field of one run, fixed colour scale across frames
  right  its deviation from the (weighted) ensemble mean, diverging scale
The frame title gives that run's uncertain inputs.

Frames must be equally likely outcomes. PCE/SC designs place runs on
quadrature nodes with unequal weights, so the design is read from
<campaign_dir>/sobols.yml -> campaign_info and each run is matched to its node:
  equal weights   (e.g. order-1 Gauss, 2^d runs) every run once, shuffled
  unequal weights frames resampled with the quadrature weights
A quadrature design shows only a few levels per input and no tails; use an
MC/QMC campaign (or a surrogate) for a HOP of the full input distribution.

Array axis 0 is drawn on the vertical axis, axis 1 on the horizontal axis.

    python3 PlotHOPField.py <campaign_dir> [--qoi rdf_t] [--n_frames 60] [--fps 2]
"""

import os
import glob
import json
import argparse

import numpy as np
import yaml
import chaospy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation


def LoadEnsembleField(campaign_dir, qoi, names):
    """Return (fields [n_runs, n0, n1], inputs [n_runs, n_params], axes dict)."""
    runs = sorted(glob.glob(os.path.join(campaign_dir, "runs", "run_*")),
                  key=lambda s: int(s.rsplit("_", 1)[-1]))
    fields, inputs = [], []
    for r in runs:
        with open(os.path.join(r, "md_output.json")) as f:
            out = json.load(f)
        with open(os.path.join(r, "md_input.json")) as f:
            inp = json.load(f)
        fields.append(out[qoi])
        inputs.append([inp[n] for n in names])
    return np.array(fields), np.array(inputs), out["axes"][qoi]


def QuadratureWeights(info, inputs, names):
    """Normalised weight of each run, matched to the regenerated sampler nodes."""
    sampler = info["sampler"]
    if sampler["type"] not in ("PCESampler", "SCSampler"):
        return np.full(len(inputs), 1.0 / len(inputs))      # MC/QMC: equally likely
    unc = info["uncertain_params"]
    joint = cp.J(*[getattr(cp, unc[n]["dist"])(*unc[n]["args"]) for n in names])
    kw = sampler["kwargs"]
    nodes, w = cp.generate_quadrature(kw["polynomial_order"], joint, rule=kw.get("rule", "G"))
    idx = [np.argmin(np.abs(nodes.T - x).sum(axis=1)) for x in inputs]
    w = w[idx]
    return w / w.sum()


def FrameOrder(weights, n_frames, seed=0):
    rng = np.random.default_rng(seed)
    if np.ptp(weights) < 1e-12:
        return rng.permutation(len(weights))
    return rng.choice(len(weights), size=n_frames, p=weights)


def plotHOPField(campaign_dir, qoi="rdf_t", n_frames=60, fps=2, plot_path=None, labels=None):
    with open(os.path.join(campaign_dir, "sobols.yml")) as f:
        info = yaml.safe_load(f)["campaign_info"]
    names = info.get("param_order") or list(info["uncertain_params"])
    labels = labels or info.get("labels", {}) or {}

    G, X, axes = LoadEnsembleField(campaign_dir, qoi, names)
    w = QuadratureWeights(info, X, names)
    order = FrameOrder(w, n_frames)
    mean = np.tensordot(w, G, axes=1)

    (a0, v0), (a1, v1) = list(axes.items())       # axis 0 vertical, axis 1 horizontal
    v0, v1 = np.asarray(v0), np.asarray(v1)
    ext = [v1[0], v1[-1], v0[0], v0[-1]]
    dev_lim = np.quantile(np.abs(G - mean), 0.995)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    im1 = ax1.imshow(G[order[0]], origin="lower", aspect="auto", extent=ext, cmap="viridis",
                     vmin=0, vmax=np.quantile(G, 0.999))
    im2 = ax2.imshow(G[order[0]] - mean, origin="lower", aspect="auto", extent=ext, cmap="RdBu_r",
                     vmin=-dev_lim, vmax=dev_lim)
    qlab = labels.get(qoi, qoi)
    fig.colorbar(im1, ax=ax1, label=qlab)
    fig.colorbar(im2, ax=ax2, label="Deviation from ensemble mean")
    for ax, title in ((ax1, "One possible outcome"), (ax2, "Deviation from ensemble mean")):
        ax.set(xlabel=labels.get(a1, a1), ylabel=labels.get(a0, a0), title=title)
    sup = fig.suptitle("")

    def frame(k):
        j = order[k]
        im1.set_data(G[j])
        im2.set_data(G[j] - mean)
        sup.set_text("  ".join(f"{n}={v:.3g}" for n, v in zip(names, X[j]))
                     + f"   (run {j + 1}, frame {k + 1}/{len(order)})")
        return im1, im2, sup

    folder = os.path.join(plot_path or campaign_dir, "EnsemblePlots", "mdPlots", "HOP")
    os.makedirs(folder, exist_ok=True)
    outfile = os.path.join(folder, f"{qoi}_HOP.gif")
    animation.FuncAnimation(fig, frame, frames=len(order), blit=False).save(
        outfile, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    print(f"[INFO] saved {outfile}  ({len(order)} frames, {len(set(order))}/{len(G)} distinct runs)")
    return outfile


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Hypothetical Outcome Plot of a 2D QoI")
    p.add_argument("campaign_dir")
    p.add_argument("--qoi", default="rdf_t")
    p.add_argument("--n_frames", type=int, default=60, help="frames when resampling unequal weights")
    p.add_argument("--fps", type=float, default=2)
    p.add_argument("--plot_path", default=None, help="output root (default: the campaign dir)")
    args = p.parse_args()
    plotHOPField(args.campaign_dir, args.qoi, args.n_frames, args.fps, args.plot_path)
