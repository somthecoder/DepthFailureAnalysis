"""Regions, per-image metrics and bootstrap aggregation (see CLAUDE.md, "Metrics")."""
import numpy as np

from .align import dilate, erode

PIXEL_METRICS = ("absrel", "rmse", "delta1", "behind_rate", "infront_rate")


def regions(s, erode_px, dilate_px):
    """Region masks, all intersected with valid. Empty hard mask -> hard regions empty, rest = whole."""
    hard_dil = dilate(s.hard_mask, dilate_px)
    r = {
        "hard_interior": erode(s.hard_mask, erode_px),
        "mirror_interior": erode(s.mask_mirror, erode_px),
        "glass_interior": erode(s.mask_glass, erode_px),
        "boundary": hard_dil & ~erode(s.hard_mask, erode_px),
        "rest": ~hard_dil,
        "whole": np.ones_like(s.valid),
    }
    return {k: v & s.valid for k, v in r.items()}


def pixel_metrics(p, g, delta=1.25, behind_factor=1.25):
    """p, g: 1-D arrays of predicted and GT depth (> 0) over one region."""
    ratio = p / g
    return {
        "absrel": float(np.mean(np.abs(p - g) / g)),
        "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
        "delta1": float(np.mean(np.maximum(ratio, 1 / ratio) < delta)),
        "behind_rate": float(np.mean(p > behind_factor * g)),
        "infront_rate": float(np.mean(p < g / behind_factor)),
    }


def reflection_rate(p, g, virtual, separation=0.25):
    """Over pixels where virtual depth is known and differs from the surface by > separation (relative):
    fraction where the prediction is closer (in log depth) to the virtual depth than to the surface.
    Returns (rate, n_eligible)."""
    ok = (virtual > 0) & (np.abs(virtual - g) / g > separation)
    n = int(ok.sum())
    if n == 0:
        return np.nan, 0
    lp = np.log(p[ok])
    closer_virtual = np.abs(lp - np.log(virtual[ok])) < np.abs(lp - np.log(g[ok]))
    return float(np.mean(closer_virtual)), n


def image_metrics(s, depth_pred, cfg):
    """All metrics for one aligned prediction. Returns list of (region, metric, value)."""
    th, rg = cfg["thresholds"], cfg["regions"]
    out = []
    for name, m in regions(s, rg["erode_px"], rg["dilate_px"]).items():
        n = int(m.sum())
        if n < rg["min_region_pixels"]:
            vals = {k: np.nan for k in PIXEL_METRICS}
        else:
            vals = pixel_metrics(depth_pred[m], s.depth[m], th["delta"], th["behind_factor"])
        vals["n_pixels"] = n
        if s.depth_virtual is not None and name in ("mirror_interior", "hard_interior"):
            mm = m & s.mask_mirror
            rate, n_ref = reflection_rate(depth_pred[mm], s.depth[mm], s.depth_virtual[mm], th["virtual_separation"])
            vals["reflection_rate"] = rate if n_ref >= rg["min_region_pixels"] else np.nan
            vals["reflection_n_pixels"] = n_ref
        out += [(name, k, v) for k, v in vals.items()]
    return out


def bootstrap_mean_ci(values, n_boot=1000, seed=0, alpha=0.05):
    """Mean over images and percentile CI from resampling images. NaNs (region absent) are dropped first."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(lo), float(hi), int(v.size)


def bootstrap_ratio_ci(num, den, n_boot=1000, seed=0, alpha=0.05):
    """Ratio of means mean(num)/mean(den) over paired images (both finite), CI by resampling images."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    ok = np.isfinite(num) & np.isfinite(den)
    num, den = num[ok], den[ok]
    if num.size == 0:
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, num.size, size=(n_boot, num.size))
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = num[idx].mean(axis=1) / den[idx].mean(axis=1)
        point = num.mean() / den.mean() if den.mean() > 0 else np.nan
    boots = boots[np.isfinite(boots)]  # resamples with zero denominator are undefined, not evidence
    if boots.size == 0:
        return point, np.nan, np.nan, int(num.size)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi), int(num.size)
