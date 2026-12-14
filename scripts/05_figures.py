"""Figures (matplotlib, PNG + PDF in figures/). Figures 1 to 5 (6, the sanity sheets, come from 01_prepare_data.py).

  1  qualitative grid of 6 mirror/glass images chosen by a stated rule (see select_fig1)
  2  AbsRel and delta1 by region x model, for mirrors (Mirror3D) and glass (Booster), with 95% CIs over images
  3  behind-surface / in-front rates in hard regions, and the reflection rate on Mirror3D mirrors
  4  low light: AbsRel vs darkening level per model and dataset, Marigold uncertainty vs level; example strip
  5  disagreement: ROC, sparsification, AUROC vs light level and by region (reads results/disagreement_*.csv); example maps

Reads results/summary.csv (figs 2-4) and results/disagreement_*.csv (fig 5). Usage: python scripts/05_figures.py [--figs 2 3] [--condition clean]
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


def select_fig1(metrics_path):
    """Selection rule for figure 1 (stated in docs/results_log.md): per (dataset, category) in
    [(mirror3d_nyu, mirror), (booster, glass)], rank images by the behind-surface rate in hard_interior averaged over the
    three models (clean, fit_outside; images where the region has >= 200 px), ties broken by mean hard_interior AbsRel,
    then sample id. Take the lowest, the median ((n-1)//2) and the highest. Returns [(dataset, sample_id, behind, absrel, tag)]."""
    m = pd.read_csv(metrics_path, dtype={"sample_id": str})
    d = m[(m.condition == "clean") & (m.align_variant == "fit_outside") & (m.region == "hard_interior")
          & m.metric.isin(["behind_rate", "absrel"])]
    picks = []
    for ds, cat in (("mirror3d_nyu", "mirror"), ("booster", "glass")):
        w = d[(d.dataset == ds) & (d.category == cat)].pivot_table(index="sample_id", columns="metric", values="value",
                                                                   aggfunc="mean").dropna().reset_index()
        w = w.sort_values(["behind_rate", "absrel", "sample_id"]).reset_index(drop=True)
        for i, tag in ((len(w) - 1, "highest"), ((len(w) - 1) // 2, "median"), (0, "lowest")):
            picks.append((ds, w.sample_id[i], w.behind_rate[i], w.absrel[i], f"{cat}, {tag} of {len(w)}"))
    return picks


def fig1(out):
    """Qualitative grid: RGB | GT | each model (GT-aligned, fit_outside) | log error map per model."""
    from depthfail.align import fit_mask, to_depth  # noqa: E402
    from depthfail.data.common import load_sample  # noqa: E402
    cfg = load_config()
    dr = cfg["depth_range"]
    picks = select_fig1(REPO / cfg["paths"]["results"] / "metrics.csv")
    depth_cmap = matplotlib.colormaps["viridis"].with_extremes(bad="#d9d9d9")
    err_cmap = matplotlib.colormaps["RdBu_r"].with_extremes(bad="#d9d9d9")
    emax = np.log(2.0)
    cols = ["input (outline = mirror/glass)", "ground truth (surface)"] + [lbl for _, lbl, _ in MODELS] \
        + [f"error: {lbl}" for _, lbl, _ in MODELS]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(17, 2.0 * len(picks) + 0.6))
    for r, (ds, sid, behind, absrel, tag) in enumerate(picks):
        smp = load_sample(REPO / cfg["paths"]["processed"] / ds / f"{sid}.npz")
        fit = fit_mask(smp.valid, smp.hard_mask, "fit_outside", cfg["align"]["exclude_dilate_px"])
        g = np.where(smp.valid, smp.depth, np.nan)
        vmin, vmax = np.nanpercentile(g, [2, 98])
        ims = [(smp.rgb, {}), (g, dict(cmap=depth_cmap, vmin=vmin, vmax=vmax))]
        errs = []
        for m, _, _ in MODELS:
            with np.load(REPO / cfg["paths"]["cache"] / m / ds / f"{sid}__clean.npz") as z:
                p, _ = to_depth(z["pred"], str(z["space"]), smp.depth, fit, "fit_outside", dr["min"], dr["max"])
            ims.append((p, dict(cmap=depth_cmap, vmin=vmin, vmax=vmax)))
            errs.append((np.where(smp.valid, np.log(p / np.where(smp.valid, smp.depth, 1)), np.nan),
                         dict(cmap=err_cmap, vmin=-emax, vmax=emax)))
        for c, (im, kw) in enumerate(ims + errs):
            a = axes[r, c]
            h = a.imshow(im, aspect="auto", interpolation="nearest" if c else "antialiased", **kw)
            if c != 1:
                a.contour(smp.hard_mask, levels=[0.5], colors="#ff2d95" if c in (0,) else "#191919", linewidths=0.7)
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if r == 0:
                a.set_title(cols[c], fontsize=9, color=TEXT)
            if c == 5:
                err_h = h
        name = "Mirror3D" if ds == "mirror3d_nyu" else "Booster"
        axes[r, 0].set_ylabel(f"{name} {sid}\n{tag}\nbehind {behind:.2f}, AbsRel {absrel:.2f}", fontsize=8, color=TEXT)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.93, bottom=0.085, wspace=0.03, hspace=0.06)
    x0, x1 = axes[-1, 5].get_position().x0, axes[-1, 7].get_position().x1
    cb = fig.colorbar(err_h, cax=fig.add_axes((x0 + 0.05 * (x1 - x0), 0.05, 0.9 * (x1 - x0), 0.01)), orientation="horizontal")
    cb.set_ticks(np.log([0.5, 0.8, 1, 1.25, 2]), labels=["0.5x\n(in front)", "0.8x", "1x", "1.25x", "2x\n(behind)"])
    cb.ax.tick_params(labelsize=8, colors=TEXT2, labelcolor=TEXT)
    cb.set_label("prediction / GT (log scale)", fontsize=8, color=TEXT)
    fig.suptitle("Clean images; predictions scale-and-shift aligned to GT outside mirror/glass; depth colour scale per row "
                 "(GT 2nd-98th percentile, dark = near); grey = no GT. Rows chosen by rule: lowest / median / highest "
                 "behind-surface rate (mean of 3 models).", fontsize=9, color=TEXT2)
    save(fig, out / "fig1_qualitative")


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


LEVELS = [("clean", "clean"), ("dark_k0.3", "0.3"), ("dark_k0.1", "0.1"), ("dark_k0.03", "0.03")]
DS_LABELS = [("booster", "Booster (all 38 scenes)"), ("mirror3d_nyu", "Mirror3D (125)"), ("nyu_control", "NYUv2 controls (20)")]


def fig4(s_all, out, _cond):
    """AbsRel (whole image, fit_outside) vs darkening level per model and dataset; Marigold uncertainty vs level."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    x = np.arange(len(LEVELS))
    for ax, (ds, title) in zip(axes[:3], DS_LABELS):
        style(ax)
        for m, lbl, c in MODELS:
            vals = [get_cat(s_all, ds, m, "fit_outside", "whole", "absrel", cond) for cond, _ in LEVELS]
            mean = np.array([v[0] for v in vals]); lo = np.array([v[1] for v in vals]); hi = np.array([v[2] for v in vals])
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
            ax.plot(x, mean, "-o", color=c, lw=2, ms=5, label=lbl)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xticks(x, [l for _, l in LEVELS])
        ax.set_xlabel("light level k (fraction of photons)", fontsize=8, color=TEXT2)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("AbsRel, whole image (lower is better)", fontsize=9, color=TEXT)
    ax = axes[3]
    style(ax)
    c = dict((m, col) for m, _, col in MODELS)["marigold"]
    for (ds, title), ls in zip(DS_LABELS, ["-", "--", ":"]):
        vals = [get_cat(s_all, ds, "marigold", "fit_outside", "whole", "uncertainty", cond) for cond, _ in LEVELS]
        mean = np.array([v[0] for v in vals])
        ax.plot(x, mean, ls, marker="o", color=c, lw=2, ms=5)
        ax.annotate(title.split(" (")[0], (x[-1] + 0.08, mean[-1]), fontsize=8, color=TEXT, va="center")
    ax.set_xticks(x, [l for _, l in LEVELS])
    ax.set_xlim(-0.3, 4.3)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("light level k", fontsize=8, color=TEXT2)
    ax.set_title("Marigold ensemble uncertainty", fontsize=10, color=TEXT, loc="left")
    ax.set_ylabel("mean uncertainty (Marigold units)", fontsize=9, color=TEXT)
    handles = [plt.Line2D([], [], marker="o", color=c, label=lbl) for _, lbl, c in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Simulated low light (shot + read noise, no gain); scale and shift fitted outside mirror/glass per condition; "
                 "bands = 95% bootstrap CI over images", fontsize=8.5, color=TEXT2, y=0.03)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    save(fig, out / "fig4_low_light")

    # example strip: one image at every level, for the report
    from depthfail.darken import darken  # noqa: E402
    from depthfail.data.common import load_sample  # noqa: E402
    import zlib  # noqa: E402
    cfg = load_config()
    d = cfg["darken"]
    ds, sid = "mirror3d_nyu", "46"
    smp = load_sample(REPO / cfg["paths"]["processed"] / ds / f"{sid}.npz")
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.6))
    for a, (cond, lbl) in zip(axes, LEVELS):
        if cond == "clean":
            im = smp.rgb
        else:
            seed = zlib.crc32(f"{d['seed']}/{ds}/{sid}/{cond}".encode())  # same seed as scripts/02_run_models.py
            im = darken(smp.rgb, float(cond[len("dark_k"):]), seed, d["full_well"], d["read_noise"], d["gain"])
        a.imshow(im)
        a.set_title(f"k = {lbl}" if cond != "clean" else "clean", fontsize=9, color=TEXT)
        a.axis("off")
    fig.tight_layout()
    save(fig, out / "fig4_examples")


def fig5(out):
    """ROC and sparsification curves for disagreement D (and Marigold uncertainty U); AUROC by condition and by region."""
    res = REPO / "results"
    ds_ = pd.read_csv(res / "disagreement_summary.csv")
    cv = pd.read_csv(res / "disagreement_curves.csv")
    col = {m: c for m, _, c in MODELS}
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.35]})
    # A: ROC (all images, whole image)
    ax = axes[0]
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls=":")
    for m, lbl, c in MODELS:
        for cond, ls in (("clean", "-"), ("dark_k0.03", "--")):
            r = cv[(cv.dataset == "all") & (cv.condition == cond) & (cv.curve == "roc") & (cv.model == m) & (cv.signal == "D")]
            ax.plot(r.x, r.y, ls, color=c, lw=2)
    ax.set_xlabel("false positive rate", fontsize=8, color=TEXT2)
    ax.set_ylabel("true positive rate (bad pixels found)", fontsize=9, color=TEXT)
    ax.set_title("ROC of D, all images", fontsize=10, color=TEXT, loc="left")
    ax.legend(handles=[plt.Line2D([], [], color=TEXT2, ls="-", label="clean"),
                       plt.Line2D([], [], color=TEXT2, ls="--", label="k = 0.03")], fontsize=8, frameon=False, loc="lower right")
    # B: sparsification for Marigold (clean, all images)
    ax = axes[1]
    style(ax)
    sp = cv[(cv.dataset == "all") & (cv.condition == "clean") & (cv.curve == "spars") & (cv.model == "marigold")]
    for sig, lbl, ls, c in (("oracle", "oracle (true error)", "-", TEXT), ("D", "disagreement D", "-", col["marigold"]),
                            ("U", "Marigold uncertainty U", "--", col["marigold"]), ("random", "random", ":", TEXT2)):
        r = sp[sp.signal == sig]
        ax.plot(100 * r.x, r.y, ls, color=c, lw=2, label=lbl)
    ax.set_xlabel("pixels removed, most-flagged first (%)", fontsize=8, color=TEXT2)
    ax.set_ylabel("AbsRel of remaining pixels", fontsize=9, color=TEXT)
    ax.set_title("Sparsification, Marigold, clean", fontsize=10, color=TEXT, loc="left")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False)
    # C: AUROC vs light level (all images, whole)
    ax = axes[2]
    style(ax)
    x = np.arange(len(LEVELS))
    def auc(ds, cat, m, sig, cond, region):
        r = ds_[(ds_.dataset == ds) & (ds_.category == cat) & (ds_.model == m) & (ds_.signal == sig) & (ds_.condition == cond)
                & (ds_.region == region) & (ds_.metric == "auroc")]
        return (np.nan,) * 3 + (0,) if r.empty else tuple(r.iloc[0][["mean", "ci_lo", "ci_hi", "n_images"]])
    for m, lbl, c in MODELS:
        for sig, ls, mfc in (("D", "-", c), ("U", "--", "white")):
            if sig == "U" and m != "marigold":
                continue
            v = np.array([auc("all", "all", m, sig, cond, "whole")[:3] for cond, _ in LEVELS])
            ax.fill_between(x, v[:, 1], v[:, 2], color=c, alpha=0.12, lw=0)
            ax.plot(x, v[:, 0], ls, marker="o", color=c, mfc=mfc, mec=c, lw=2, ms=6)
    ax.axhline(0.7, color=TEXT2, lw=1, ls=":")
    ax.text(3.45, 0.7, "0.7", fontsize=8, color=TEXT2, va="center", ha="right", bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xticks(x, [l for _, l in LEVELS])
    ax.set_xlim(-0.3, 3.5)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("light level k", fontsize=8, color=TEXT2)
    ax.set_ylabel("AUROC (0.5 = chance)", fontsize=9, color=TEXT)
    ax.set_title("AUROC vs light, all images", fontsize=10, color=TEXT, loc="left")
    ax.legend(handles=[plt.Line2D([], [], color=TEXT2, marker="o", label="disagreement D"),
                       plt.Line2D([], [], color=col["marigold"], ls="--", marker="o", mfc="white", label="Marigold U")],
              fontsize=8, frameon=False, loc="lower left")
    # D: AUROC by region (clean)
    ax = axes[3]
    style(ax)
    groups = [("all", "all", "whole", "whole\nimage"), ("all", "all", "rest", "rest of\nimage"),
              ("mirror3d_nyu", "all", "mirror_interior", "inside\nmirrors"), ("booster", "all", "glass_interior", "inside\nglass")]
    for i, (dset, cat, region, _) in enumerate(groups):
        for j, (m, _, c) in enumerate(MODELS):
            mean, lo, hi, n = auc(dset, cat, m, "D", "clean", region)
            xx = i + (j - 1) * 0.27
            if np.isfinite(mean):
                dots(ax, xx, mean, lo, hi, c)
                ax.text(xx, 0.515, f"{n:.0f}", fontsize=7, color=TEXT2, ha="center")
    ax.axhline(0.7, color=TEXT2, lw=1, ls=":")
    ax.set_xticks(range(len(groups)), [g[3] for g in groups], fontsize=8)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("AUROC of D by region, clean", fontsize=10, color=TEXT, loc="left")
    ax.text(-0.5, 0.54, "n images per dot:", fontsize=7, color=TEXT2)
    handles = [plt.Line2D([], [], marker="o", color=c, label=f"{lbl} (bad pixels of this model)") for _, lbl, c in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Cross-model disagreement D (no ground truth) as a detector of bad pixels (error > 25%); "
                 "means over images, bands/bars = 95% bootstrap CI", fontsize=9, color=TEXT2, y=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, out / "fig5_disagreement")

    # example maps: one Mirror3D image, clean and darkest
    import zlib  # noqa: E402
    from depthfail.align import fit_mask, to_depth  # noqa: E402
    from depthfail.data.common import load_sample  # noqa: E402
    from depthfail.disagreement import disagreement_map  # noqa: E402
    cfg = load_config()
    dr = cfg["depth_range"]
    BAD_CMAP = matplotlib.colormaps["Greys"].with_extremes(bad="#cfe3f7")
    dset, sid = "mirror3d_nyu", "46"
    smp = load_sample(REPO / cfg["paths"]["processed"] / dset / f"{sid}.npz")
    fit = fit_mask(smp.valid, smp.hard_mask, "fit_outside", cfg["align"]["exclude_dilate_px"])
    fig, axes = plt.subplots(2, 4, figsize=(12, 4.6))
    for row, cond in enumerate(("clean", "dark_k0.03")):
        preds = {}
        for m, _, _ in MODELS:
            with np.load(REPO / cfg["paths"]["cache"] / m / dset / f"{sid}__{cond}.npz") as z:
                preds[m] = (z["pred"], str(z["space"]))
                if m == "marigold":
                    U = z["extras_uncertainty"]
        D = disagreement_map(preds, "depthpro", dr["min"], dr["max"])
        p, _ = to_depth(*preds["marigold"], smp.depth, fit, "fit_outside", dr["min"], dr["max"])
        ratio = np.where(smp.valid, p / np.where(smp.valid, smp.depth, 1), 1)
        bad = (np.maximum(ratio, 1 / ratio) > 1.25) & smp.valid
        if cond == "clean":
            rgb = smp.rgb
        else:
            from depthfail.darken import darken  # noqa: E402
            d = cfg["darken"]
            rgb = darken(smp.rgb, 0.03, zlib.crc32(f"{d['seed']}/{dset}/{sid}/{cond}".encode()), d["full_well"], d["read_noise"], d["gain"])
        vmax = np.percentile(D, 99)
        panels = [(rgb, None, "input" if cond == "clean" else "input, k = 0.03"),
                  (D, dict(cmap="magma", vmin=0, vmax=vmax), "disagreement D (no GT)"),
                  (np.where(smp.valid, bad.astype(float), np.nan), dict(cmap=BAD_CMAP, vmin=0, vmax=1.3), "Marigold bad pixels (blue = no GT)"),
                  (U, dict(cmap="magma", vmin=0, vmax=np.percentile(U, 99)), "Marigold uncertainty U")]
        for a, (im, kw, t) in zip(axes[row], panels):
            a.imshow(im, **(kw or {}))
            a.contour(smp.mask_mirror, levels=[0.5], colors="#00b894", linewidths=0.8)
            a.set_title(t, fontsize=9, color=TEXT)
            a.axis("off")
    fig.suptitle(f"Mirror3D image {sid}: green outline = mirror; colour scales per panel (99th percentile)", fontsize=9, color=TEXT2)
    fig.tight_layout()
    save(fig, out / "fig5_examples")


def get_cat(s_all, ds, model, variant, region, metric, cond):
    """Pooled (category == 'all') dataset-level mean and CI, bootstrapped over all images of the dataset."""
    r = s_all[(s_all.dataset == ds) & (s_all.category == "all") & (s_all.model == model) & (s_all.align_variant == variant)
              & (s_all.region == region) & (s_all.metric == metric) & (s_all.condition == cond)]
    return (np.nan,) * 3 if r.empty else tuple(r.iloc[0][["mean", "ci_lo", "ci_hi"]])


def save(fig, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.png", dpi=200)
    fig.savefig(f"{stem}.pdf", metadata={"CreationDate": None})  # no timestamp: unchanged figures stay unchanged in git
    plt.close(fig)
    print("->", f"{stem}.png/.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--figs", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--condition", default="clean")
    ap.add_argument("--limit", type=int, default=None, help="unused; figures read the summary")
    ap.add_argument("--device", default="cpu", help="unused")
    args = ap.parse_args()
    cfg = load_config(args.config)
    s_all = pd.read_csv(REPO / cfg["paths"]["results"] / "summary.csv")
    s = s_all[s_all.condition == args.condition]
    out = REPO / cfg["paths"]["figures"]
    for f in args.figs:
        if f == 1:
            fig1(out)
        elif f == 4:
            fig4(s_all, out, args.condition)
        elif f == 5:
            fig5(out)
        else:
            {2: fig2, 3: fig3}[f](s, out, args.condition)


if __name__ == "__main__":
    main()
