"""Figures (matplotlib, PNG + PDF in figures/). Implemented so far: 2 and 3 (Phase 3).

  2  AbsRel and delta1 by region x model, for mirrors (Mirror3D) and glass (Booster), with 95% CIs over images
  3  behind-surface / in-front rates in hard regions, and the reflection rate on Mirror3D mirrors

Reads results/summary.csv only. Usage: python scripts/05_figures.py [--figs 2 3] [--condition clean]
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from depthfail.config import REPO, load_config

# Reference palette, categorical slots 1-3 (validated all-pairs in light mode; see dataviz palette.md).
MODELS = [("dav2", "Depth Anything V2", "#257de0"), ("marigold", "Marigold", "#f47230"), ("depthpro", "Depth Pro", "#00b894")]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
PANELS = [("mirror3d_nyu", "mirror", "Mirrors (Mirror3D / NYUv2)", "nyu_control", "control"),
          ("booster", "glass", "Glass (Booster)", "booster", "control")]
REGIONS = [("hard_interior", "inside\nmirror/glass"), ("boundary", "boundary"), ("rest", "rest of\nimage"),
           ("control", "control\nscenes")]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def get(s, ds, cat, model, variant, region, metric):
    r = s[(s.dataset == ds) & (s.category == cat) & (s.model == model) & (s.align_variant == variant)
          & (s.region == region) & (s.metric == metric)]
    return (np.nan,) * 3 + (0,) if r.empty else tuple(r.iloc[0][["mean", "ci_lo", "ci_hi", "n_images"]])


def dots(ax, x, mean, lo, hi, color, filled=True):
    ax.errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", ms=6, color=color, mfc=color if filled else "white",
                mec=color, mew=1.5, elinewidth=2, capsize=0)


def fig2(s, out, cond):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    for col, (ds, cat, title, cds, ccat) in enumerate(PANELS):
        for row, (metric, ylabel, log) in enumerate((("absrel", "AbsRel (lower is better)", True),
                                                     ("delta1", "δ1 (higher is better)", False))):
            ax = axes[row, col]
            style(ax)
            for i, (reg, _) in enumerate(REGIONS):
                for j, (m, _, c) in enumerate(MODELS):
                    if reg == "control":
                        mean, lo, hi, n = get(s, cds, ccat, m, "fit_outside", "whole", metric)
                    else:
                        mean, lo, hi, n = get(s, ds, cat, m, "fit_outside", reg, metric)
                    if np.isfinite(mean):
                        dots(ax, i + (j - 1) * 0.22, mean, lo, hi, c)
            ax.set_yscale("log" if log else "linear")
            if log:
                ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.02, 0.03, 0.05, 0.1, 0.2, 0.4]))
                ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            else:
                ax.set_ylim(top=1.005)
            ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
            if row == 0:
                n_hard = int(get(s, ds, cat, "dav2", "fit_outside", "hard_interior", "absrel")[3])
                n_ctrl = int(get(s, cds, ccat, "dav2", "fit_outside", "whole", "absrel")[3])
                ax.set_title(f"{title}: {n_hard} images; control: {n_ctrl} images", fontsize=10, color=TEXT, loc="left")
        axes[1, col].set_xticks(range(len(REGIONS)), [r[1] for r in REGIONS])
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=lbl) for _, lbl, c in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"Depth error by region ({cond}; scale and shift fitted outside mirror/glass; dots = mean over images, bars = 95% bootstrap CI)",
                 fontsize=9, color=TEXT2, y=0.035)
    fig.tight_layout(rect=(0, 0.05, 1, 0.965))
    save(fig, out / "fig2_error_by_region")


def fig3(s, out, cond):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    style(ax)
    groups = [("mirror3d_nyu", "mirror", "Mirrors\n(Mirror3D)"), ("booster", "glass", "Glass\n(Booster)")]
    for i, (ds, cat, _) in enumerate(groups):
        for j, (m, _, c) in enumerate(MODELS):
            x = i + (j - 1) * 0.25
            for metric, filled, dx in (("behind_rate", True, -0.04), ("infront_rate", False, 0.04)):
                mean, lo, hi, n = get(s, ds, cat, m, "fit_outside", "hard_interior", metric)
                if np.isfinite(mean):
                    dots(ax, x + dx, mean, lo, hi, c, filled)
    ax.set_xticks(range(len(groups)), [g[2] for g in groups])
    ax.set_ylim(0, 0.3)
    ax.set_ylabel("share of pixels inside mirror/glass", color=TEXT, fontsize=9)
    ax.set_title("Predicted behind (●) or in front of (○) the surface by > 25%", fontsize=10, color=TEXT, loc="left")
    ax = axes[1]
    style(ax)
    for j, (m, _, c) in enumerate(MODELS):
        mean, lo, hi, n = get(s, "mirror3d_nyu", "mirror", m, "fit_outside", "mirror_interior", "reflection_rate")
        if np.isfinite(mean):
            dots(ax, j, mean, lo, hi, c)
            ax.annotate(f"{mean:.2f}", (j + 0.12, mean), fontsize=8, color=TEXT, va="center")
    ax.set_xticks(range(3), [lbl.replace(" ", "\n", 1) for _, lbl, _ in MODELS])
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(0, 0.3)
    ax.set_ylabel("share of eligible mirror pixels", color=TEXT, fontsize=9)
    n = int(get(s, "mirror3d_nyu", "mirror", "dav2", "fit_outside", "mirror_interior", "reflection_rate")[3])
    ax.set_title(f"Closer to reflection than to mirror\n(Mirror3D, {n} images with sensor depth)", fontsize=10, color=TEXT, loc="left")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=lbl) for _, lbl, c in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"{cond}; scale and shift fitted outside mirror/glass; bars = 95% bootstrap CI over images",
                 fontsize=9, color=TEXT2, y=0.03)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    save(fig, out / "fig3_behind_surface")


def save(fig, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.png", dpi=200)
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)
    print("->", f"{stem}.png/.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--figs", nargs="+", type=int, default=[2, 3])
    ap.add_argument("--condition", default="clean")
    ap.add_argument("--limit", type=int, default=None, help="unused; figures read the summary")
    ap.add_argument("--device", default="cpu", help="unused")
    args = ap.parse_args()
    cfg = load_config(args.config)
    s = pd.read_csv(REPO / cfg["paths"]["results"] / "summary.csv")
    s = s[s.condition == args.condition]
    out = REPO / cfg["paths"]["figures"]
    for f in args.figs:
        {2: fig2, 3: fig3}[f](s, out, args.condition)


if __name__ == "__main__":
    main()
