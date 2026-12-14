"""Plot helpers (matplotlib only)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MIRROR_RGB = np.array([255, 40, 40])
GLASS_RGB = np.array([0, 220, 255])


def overlay_masks(s, alpha=0.55):
    o = s.rgb.astype(np.float32).copy()
    for m, c in ((s.mask_glass, GLASS_RGB), (s.mask_mirror, MIRROR_RGB)):
        o[m] = (1 - alpha) * o[m] + alpha * c
    o[~s.valid] *= 0.35  # darken pixels without GT
    return o.clip(0, 255).astype(np.uint8)


def _depth_im(ax, d, valid, vmin, vmax):
    a = np.ma.masked_where(~valid, d)
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("black")
    return ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")


def sanity_sheet(samples, ids, out_path, title=""):
    """One row per sample: RGB | masks (red=mirror, cyan=glass, dimmed=no GT) | GT depth | virtual depth."""
    n = len(samples)
    fig, axes = plt.subplots(n, 4, figsize=(16, 3.3 * n), squeeze=False)
    for r, (s, sid) in enumerate(zip(samples, ids)):
        v = s.depth[s.valid]
        both = v if s.depth_virtual is None else np.concatenate([v, s.depth_virtual[s.depth_virtual > 0]])
        vmin, vmax = (np.percentile(both, 1), np.percentile(both, 99)) if both.size else (0, 1)
        axes[r, 0].imshow(s.rgb)
        axes[r, 0].set_title(f"{sid} [{s.category}]", fontsize=9)
        axes[r, 1].imshow(overlay_masks(s))
        axes[r, 1].set_title(f"valid {s.valid.mean():.0%} | mirror {s.mask_mirror.mean():.1%} | glass {s.mask_glass.mean():.1%}", fontsize=8)
        im = _depth_im(axes[r, 2], s.depth, s.valid, vmin, vmax)
        rng = f"{v.min():.2f}-{v.max():.2f} m" if v.size else "no GT"
        axes[r, 2].set_title(f"GT surface depth ({rng})", fontsize=8)
        fig.colorbar(im, ax=axes[r, 2], fraction=0.035)
        if s.depth_virtual is not None:
            vv = s.depth_virtual > 0
            im = _depth_im(axes[r, 3], s.depth_virtual, vv, vmin, vmax)
            fig.colorbar(im, ax=axes[r, 3], fraction=0.035)
            mm = s.mask_mirror & vv & s.valid
            ratio = np.median(s.depth_virtual[mm] / s.depth[mm]) if mm.sum() else float("nan")
            axes[r, 3].set_title(f"virtual depth (raw in mirror), median virt/surf {ratio:.2f}", fontsize=8)
        else:
            axes[r, 3].set_title("virtual depth: n/a", fontsize=8)
        for a in axes[r]:
            a.set_xticks([]), a.set_yticks([])
    fig.suptitle(title + "   (same color scale for GT and virtual within a row)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / n))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=70)
    plt.close(fig)
