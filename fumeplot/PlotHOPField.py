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

Static exports for print (PDF + PNG, same colour scales as the animation):
  --still K       frame K of the animation as a standalone figure
  --multiples N   small multiples: ensemble mean, then N outcomes drawn exactly
                  as the animation draws its frames (deviation maps)

    python3 PlotHOPField.py <campaign_dir> [--qoi rdf_t] [--n_frames 60] [--fps 2]
                            [--xlim LO HI] [--still K] [--multiples N]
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


def _setup(campaign_dir, qoi, n_frames, labels):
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
    return dict(G=G, X=X, names=names, labels=labels, order=order, mean=mean,
                ext=[v1[0], v1[-1], v0[0], v0[-1]],
                xlabel=labels.get(a1, a1), ylabel=labels.get(a0, a0), qlab=labels.get(qoi, qoi),
                vmax=np.quantile(G, 0.999), dev_lim=np.quantile(np.abs(G - mean), 0.995))


def _symbol(d, name):
    """Math symbol from a label such as 'Temperature $T$' -> '$T$'; else the name."""
    lab = d["labels"].get(name, "")
    return lab[lab.index("$"):lab.rindex("$") + 1] if lab.count("$") >= 2 else name


def _inputs_text(d, j, sep="  ", short=False, per_line=None):
    parts = [f"{_symbol(d, n) if short else n}={v:.3g}" for n, v in zip(d["names"], d["X"][j])]
    if per_line:
        return "\n".join(", ".join(parts[i:i + per_line]) for i in range(0, len(parts), per_line))
    return sep.join(parts)


def _out_folder(campaign_dir, plot_path):
    folder = os.path.join(plot_path or campaign_dir, "EnsemblePlots", "mdPlots", "HOP")
    os.makedirs(folder, exist_ok=True)
    return folder


def _two_panel(d, j, xlim=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    im1 = ax1.imshow(d["G"][j], origin="lower", aspect="auto", extent=d["ext"], cmap="viridis",
                     vmin=0, vmax=d["vmax"])
    im2 = ax2.imshow(d["G"][j] - d["mean"], origin="lower", aspect="auto", extent=d["ext"],
                     cmap="RdBu_r", vmin=-d["dev_lim"], vmax=d["dev_lim"])
    fig.colorbar(im1, ax=ax1, label=d["qlab"])
    fig.colorbar(im2, ax=ax2, label="Deviation from ensemble mean")
    for ax, title in ((ax1, "One possible outcome"), (ax2, "Deviation from ensemble mean")):
        ax.set(xlabel=d["xlabel"], ylabel=d["ylabel"], title=title)
        if xlim:
            ax.set_xlim(*xlim)
    return fig, im1, im2


def plotHOPField(campaign_dir, qoi="rdf_t", n_frames=60, fps=2, plot_path=None, labels=None, xlim=None):
    d = _setup(campaign_dir, qoi, n_frames, labels)
    order = d["order"]
    fig, im1, im2 = _two_panel(d, order[0], xlim)
    sup = fig.suptitle("")

    def frame(k):
        j = order[k]
        im1.set_data(d["G"][j])
        im2.set_data(d["G"][j] - d["mean"])
        sup.set_text(_inputs_text(d, j) + f"   (run {j + 1}, frame {k + 1}/{len(order)})")
        return im1, im2, sup

    outfile = os.path.join(_out_folder(campaign_dir, plot_path), f"{qoi}_HOP.gif")
    animation.FuncAnimation(fig, frame, frames=len(order), blit=False).save(
        outfile, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    print(f"[INFO] saved {outfile}  ({len(order)} frames, {len(set(order))}/{len(d['G'])} distinct runs)")
    return outfile


def plotHOPStill(campaign_dir, k, qoi="rdf_t", n_frames=60, plot_path=None, labels=None, xlim=None):
    """Frame k of the animation as a standalone figure (PDF + PNG)."""
    d = _setup(campaign_dir, qoi, n_frames, labels)
    j = d["order"][k]
    fig, _, _ = _two_panel(d, j, xlim)
    fig.suptitle(_inputs_text(d, j))
    base = os.path.join(_out_folder(campaign_dir, plot_path), f"{qoi}_HOP_frame{k}")
    for ext in ("pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=200)
    plt.close(fig)
    print(f"[INFO] saved {base}.pdf/.png  (run {j + 1})")


def plotHOPMultiples(campaign_dir, n, qoi="rdf_t", n_frames=60, plot_path=None, labels=None,
                     xlim=None, ncols=None):
    """Static stand-in for the animation: ensemble mean, then n outcomes as deviation maps."""
    d = _setup(campaign_dir, qoi, n_frames, labels)
    picks = list(dict.fromkeys(d["order"]))[:n]         # first n distinct frames, animation order
    ncols = ncols or min(n + 1, 4)
    nrows = int(np.ceil((n + 1) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(2.6 * ncols + 1.2, 2.4 * nrows + 0.4),
                            sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    axs = axs.ravel()
    im0 = axs[0].imshow(d["mean"], origin="lower", aspect="auto", extent=d["ext"], cmap="viridis",
                        vmin=0, vmax=d["vmax"])
    axs[0].set_title("Ensemble mean", fontsize=9)
    for ax, j, letter in zip(axs[1:], picks, "abcdefghijklmnopqrstuvwxyz"):
        imd = ax.imshow(d["G"][j] - d["mean"], origin="lower", aspect="auto", extent=d["ext"],
                        cmap="RdBu_r", vmin=-d["dev_lim"], vmax=d["dev_lim"])
        ax.set_title(f"({letter}) " + _inputs_text(d, j, short=True, per_line=2), fontsize=8)
    for ax in axs[n + 1:]:
        ax.set_visible(False)
    for ax in axs[:n + 1]:
        if xlim:
            ax.set_xlim(*xlim)
    for ax in axs.reshape(nrows, ncols)[-1]:
        ax.set_xlabel(d["xlabel"])
    for ax in axs.reshape(nrows, ncols)[:, 0]:
        ax.set_ylabel(d["ylabel"])
    axs[0].set_title("Ensemble mean\n", fontsize=8)
    fig.colorbar(im0, ax=axs[0], label=d["qlab"], location="top", shrink=0.8, aspect=12)
    fig.colorbar(imd, ax=axs[1:n + 1].tolist(), label="Deviation from mean", shrink=0.9)
    base = os.path.join(_out_folder(campaign_dir, plot_path), f"{qoi}_HOP_multiples{n}")
    for ext in ("pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=200)
    plt.close(fig)
    print(f"[INFO] saved {base}.pdf/.png  (runs {[int(j) + 1 for j in picks]})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Hypothetical Outcome Plot of a 2D QoI")
    p.add_argument("campaign_dir")
    p.add_argument("--qoi", default="rdf_t")
    p.add_argument("--n_frames", type=int, default=60, help="frames when resampling unequal weights")
    p.add_argument("--fps", type=float, default=2)
    p.add_argument("--plot_path", default=None, help="output root (default: the campaign dir)")
    p.add_argument("--xlim", nargs=2, type=float, default=None, help="crop the horizontal axis")
    p.add_argument("--still", type=int, default=None, metavar="K", help="export frame K only (PDF+PNG)")
    p.add_argument("--multiples", type=int, default=None, metavar="N", help="export N small multiples")
    args = p.parse_args()
    kw = dict(qoi=args.qoi, n_frames=args.n_frames, plot_path=args.plot_path, xlim=args.xlim)
    if args.still is not None:
        plotHOPStill(args.campaign_dir, args.still, **kw)
    if args.multiples:
        plotHOPMultiples(args.campaign_dir, args.multiples, **kw)
    if args.still is None and not args.multiples:
        plotHOPField(args.campaign_dir, fps=args.fps, **kw)
