"""Cross-model disagreement without ground truth, and tools to score it against GT errors (see CLAUDE.md, "Disagreement").

The disagreement map itself (`disagreement_map`) never touches GT or GT masks. Only the evaluation functions
(`auroc`, `roc_at`, `sparsification`) use the GT-derived error.
"""
import numpy as np
from scipy.stats import rankdata

from .align import fit_scale_shift


def align_to_reference(pred, space, ref, min_depth, max_depth):
    """Scale-and-shift `pred` to the reference depth on ALL pixels, in the model's native space."""
    p = pred.astype(np.float64).ravel()
    r = ref.astype(np.float64).ravel()
    if space == "disparity":
        s, t = fit_scale_shift(p, 1.0 / r)
        d = 1.0 / np.maximum(s * pred + t, 1.0 / max_depth)
    elif space in ("affine_depth", "metric_depth"):
        s, t = fit_scale_shift(p, r)
        d = s * pred + t
    else:
        raise ValueError(space)
    return np.clip(d, min_depth, max_depth)


def disagreement_map(preds, ref_name, min_depth, max_depth):
    """preds: {name: (pred HxW, space)}. The reference (metric) is clamped and used as is; the others are aligned to it.
    Returns D = per-pixel std (ddof=0) of log depth across all models, float32 HxW."""
    ref = np.clip(preds[ref_name][0].astype(np.float64), min_depth, max_depth)
    logs = [np.log(ref)]
    for name, (p, space) in preds.items():
        if name != ref_name:
            logs.append(np.log(align_to_reference(p, space, ref, min_depth, max_depth)))
    return np.std(np.stack(logs), axis=0).astype(np.float32)


def auroc(score, label):
    """Area under the ROC curve via the Mann-Whitney U statistic (ties get average ranks). label: bool, True = bad."""
    label = np.asarray(label, bool)
    n1 = int(label.sum())
    n0 = label.size - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc_at(score, label, fpr_grid):
    """TPR interpolated at the given FPRs (for vertical averaging of ROC curves over images)."""
    label = np.asarray(label, bool)
    order = np.argsort(-score, kind="stable")
    s, lab = score[order], label[order]
    last = np.r_[np.nonzero(np.diff(s))[0], s.size - 1]  # last index of each distinct score (ties move together)
    tps, fps = np.cumsum(lab)[last], np.cumsum(~lab)[last]
    fpr = np.r_[0.0, fps / max(fps[-1], 1)]
    tpr = np.r_[0.0, tps / max(tps[-1], 1)]
    return np.interp(fpr_grid, fpr, tpr)


def sparsification(err, score, fractions, rng=None):
    """Mean of `err` over the pixels left after removing the top fraction x by `score` (highest first), for each x.
    score=None means oracle (sort by err itself); pass rng (and score=None) for a random ordering."""
    if rng is not None:
        order = rng.permutation(err.size)
    else:
        key = err if score is None else score
        order = np.argsort(-key, kind="stable")
    e = err[order]
    suffix_sum = np.cumsum(e[::-1])[::-1]  # suffix_sum[k] = sum(e[k:])
    n = err.size
    out = []
    for x in fractions:
        k = int(np.floor(x * n))
        out.append(suffix_sum[k] / (n - k) if k < n else np.nan)
    return np.array(out)


def ause(curve, oracle, fractions):
    """Area between a sparsification curve and the oracle curve (trapezoid rule over the removed fraction)."""
    return float(np.trapezoid(np.asarray(curve) - np.asarray(oracle), fractions))
