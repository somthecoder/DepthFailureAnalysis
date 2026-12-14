import numpy as np
import pytest

from depthfail.align import fit_mask, fit_scale_shift, to_depth
from depthfail.data.common import Sample
from depthfail.metrics import bootstrap_mean_ci, pixel_metrics, reflection_rate, regions

MIN_D, MAX_D = 0.1, 20.0


def scene(H=80, W=100, seed=0):
    rng = np.random.default_rng(seed)
    gt = rng.uniform(0.5, 8.0, (H, W))
    valid = np.ones((H, W), bool)
    hard = np.zeros((H, W), bool)
    hard[20:50, 30:70] = True
    return gt, valid, hard


# 1. pred = a*gt + b -> recovers a, b, and depth exactly
def test_affine_depth_exact():
    gt, valid, hard = scene()
    a, b = 0.37, -0.12
    pred = a * gt + b
    s, t = fit_scale_shift(pred[valid], gt[valid])
    assert np.isclose(s, 1 / a) and np.isclose(t, -b / a)
    fit = fit_mask(valid, hard, "fit_outside", 5)
    depth, info = to_depth(pred, "affine_depth", gt, fit, "fit_outside", MIN_D, MAX_D)
    assert np.allclose(depth, gt, rtol=1e-5)


# 2. pred = a/gt + b (disparity) -> recovers depth exactly
def test_disparity_exact():
    gt, valid, hard = scene()
    pred = 3.0 / gt + 0.5
    fit = fit_mask(valid, hard, "fit_outside", 5)
    depth, _ = to_depth(pred, "disparity", gt, fit, "fit_outside", MIN_D, MAX_D)
    assert np.allclose(depth, gt, rtol=1e-5)


# 3. outliers planted inside hard_mask don't change the fit_outside result
def test_outliers_in_hard_mask_ignored():
    gt, valid, hard = scene()
    pred = 2.0 * gt + 1.0
    bad = pred.copy()
    bad[hard] = 1e4
    fit = fit_mask(valid, hard, "fit_outside", 5)
    clean, i1 = to_depth(pred, "affine_depth", gt, fit, "fit_outside", MIN_D, MAX_D)
    dirty, i2 = to_depth(bad, "affine_depth", gt, fit, "fit_outside", MIN_D, MAX_D)
    assert np.isclose(i1["s"], i2["s"]) and np.isclose(i1["t"], i2["t"])
    assert np.allclose(clean[~hard], dirty[~hard])
    # ... while fit_whole is corrupted by them
    _, i3 = to_depth(bad, "affine_depth", gt, fit_mask(valid, hard, "fit_whole", 5), "fit_whole", MIN_D, MAX_D)
    assert not np.isclose(i3["s"], i1["s"])


# 4. disparity <-> depth round trip
def test_disparity_depth_roundtrip():
    gt, valid, hard = scene()
    disp = 1.0 / gt
    depth, info = to_depth(disp, "disparity", gt, valid, "fit_whole", MIN_D, MAX_D)
    assert np.isclose(info["s"], 1.0) and np.isclose(info["t"], 0.0, atol=1e-9)
    assert np.allclose(1.0 / depth, disp, rtol=1e-5)


# 5. metrics on a perfect prediction
def test_perfect_prediction_metrics():
    gt, _, _ = scene()
    m = pixel_metrics(gt.ravel(), gt.ravel())
    assert m["absrel"] == 0 and m["rmse"] == 0 and m["delta1"] == 1
    assert m["behind_rate"] == 0 and m["infront_rate"] == 0


def test_metric_values_and_clamp():
    g = np.full(100, 2.0)
    p = np.full(100, 3.0)  # 1.5x too far
    m = pixel_metrics(p, g)
    assert np.isclose(m["absrel"], 0.5) and np.isclose(m["rmse"], 1.0)
    assert m["delta1"] == 0 and m["behind_rate"] == 1 and m["infront_rate"] == 0
    # disparity aligned to <= 0 must map to max depth, and everything is clamped
    gt, valid, hard = scene()
    depth, _ = to_depth(-np.ones_like(gt), "metric_depth", gt, None, "none", MIN_D, MAX_D)
    assert depth.min() == MIN_D


def test_reflection_rate():
    g = np.full(10, 1.0)
    v = np.full(10, 2.0)
    p = np.array([1.9] * 7 + [1.05] * 3)
    rate, n = reflection_rate(p, g, v, 0.25)
    assert n == 10 and np.isclose(rate, 0.7)
    rate, n = reflection_rate(p, g, np.full(10, 1.1), 0.25)  # not separable -> no eligible pixels
    assert n == 0 and np.isnan(rate)


def test_regions_partition():
    H, W = 60, 80
    hard = np.zeros((H, W), bool)
    hard[20:40, 20:60] = True
    valid = np.ones((H, W), bool)
    s = Sample(rgb=np.zeros((H, W, 3), np.uint8), depth=np.ones((H, W), np.float32), valid=valid, hard_mask=hard,
               mask_mirror=hard.copy(), mask_glass=np.zeros_like(hard), category="mirror", source_id="t")
    r = regions(s, 3, 3)
    # hard_interior, boundary and rest are disjoint and cover everything
    total = r["hard_interior"].astype(int) + r["boundary"] + r["rest"]
    assert (total == 1).all()
    assert r["mirror_interior"].sum() == r["hard_interior"].sum() and r["glass_interior"].sum() == 0


def test_bootstrap_ci_contains_mean():
    mean, lo, hi, n = bootstrap_mean_ci([1.0, 2.0, np.nan, 3.0, 4.0], n_boot=500, seed=0)
    assert n == 4 and mean == 2.5 and lo <= mean <= hi


if __name__ == "__main__":
    pytest.main([__file__])
