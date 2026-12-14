"""Least-squares scale-and-shift alignment of a prediction to GT, in the model's native space (see CLAUDE.md)."""
import cv2
import numpy as np

VARIANTS = ("fit_outside", "fit_whole", "none")


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(mask, r):
    if r <= 0:
        return mask.copy()
    return cv2.dilate(mask.astype(np.uint8), disk(r)).astype(bool)


def erode(mask, r):
    if r <= 0:
        return mask.copy()
    # pixels outside the image count as "inside the mask" (cv2 default), so the image border doesn't erode masks
    return cv2.erode(mask.astype(np.uint8), disk(r)).astype(bool)


def fit_mask(valid, hard_mask, variant, exclude_dilate_px):
    if variant == "fit_outside":
        return valid & ~dilate(hard_mask, exclude_dilate_px)
    if variant == "fit_whole":
        return valid.copy()
    raise ValueError(variant)


def fit_scale_shift(p, g):
    """argmin_{s,t} sum (s*p + t - g)^2, closed form via lstsq on [p, 1]."""
    A = np.stack([p.astype(np.float64), np.ones(p.size)], axis=1)
    (s, t), *_ = np.linalg.lstsq(A, g.astype(np.float64), rcond=None)
    return float(s), float(t)


def to_depth(pred, space, gt, fit, variant, min_depth, max_depth):
    """Return (aligned depth HxW float32, info dict). For variant 'none' only metric_depth is allowed.

    disparity:    fit s*p + t to 1/gt, depth = 1 / max(s*p + t, 1/max_depth)
    affine_depth: fit s*p + t to gt
    metric_depth: 'none' -> pred as is; otherwise fit s*p + t to gt
    Final depth is clamped to [min_depth, max_depth].
    """
    pred = pred.astype(np.float64)
    info = {"s": np.nan, "t": np.nan, "n_fit": int(fit.sum()) if fit is not None else 0}
    if variant == "none":
        if space != "metric_depth":
            raise ValueError("align=none only makes sense for metric_depth")
        depth = pred
    elif space == "disparity":
        s, t = fit_scale_shift(pred[fit], 1.0 / gt[fit])
        depth = 1.0 / np.maximum(s * pred + t, 1.0 / max_depth)
        info.update(s=s, t=t)
    elif space in ("affine_depth", "metric_depth"):
        s, t = fit_scale_shift(pred[fit], gt[fit])
        depth = s * pred + t
        info.update(s=s, t=t)
    else:
        raise ValueError(space)
    return np.clip(depth, min_depth, max_depth).astype(np.float32), info


def variants_for(space):
    return ("none", "fit_outside", "fit_whole") if space == "metric_depth" else ("fit_outside", "fit_whole")
