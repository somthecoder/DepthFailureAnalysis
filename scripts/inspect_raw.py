"""Reproduce the raw-data checks behind docs/data_notes.md. Prints to stdout; we save it to
results/data_inspection.txt.

1. Mirror3D id -> NYUv2 .mat index (IoU with NYU's own 'mirror' label for offsets -1 / 0).
2. Mirror3D refined depth = (uint16(depths*1000) + delta) mod 2^16: planarity inside each mirror,
   agreement with the annotated plane JSON, raw/refined inside mirrors, refined vs raw outside.
3. Booster per-scene table: calibration, depth range, mask_cat class fractions, mask_00 vs GT.

Usage: python scripts/inspect_raw.py [--limit N] [--device cpu]
"""
import argparse
import json

import numpy as np
import pandas as pd
from PIL import Image

from depthfail.config import REPO, load_config
from depthfail.data import booster, mirror3d_nyu
from depthfail.data.mirror3d_nyu import CX, CY, FX, FY


def onplane_frac(z, msk, rng, tol=0.01, iters=200):
    """RANSAC: for any plane, 1/z is affine in (u, v). Fraction of mask pixels within tol of the best fit."""
    H, W = z.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    ok = msk & (z > 0)
    if ok.sum() < 50:
        return np.nan
    M = np.c_[u[ok], v[ok], np.ones(ok.sum())]
    Z = 1 / z[ok]
    best = 0
    for _ in range(iters):
        s = rng.choice(len(Z), 3, replace=False)
        try:
            p = np.linalg.solve(M[s], Z[s])
        except np.linalg.LinAlgError:
            continue
        best = max(best, int((np.abs(M @ p - Z) / Z < tol).sum()))
    return best / msk.sum()


def mirror3d_checks(raw, limit):
    nyu = mirror3d_nyu.NYUMat(raw / "nyuv2" / "nyu_depth_v2_labeled.mat")
    ann = raw / "mirror3d" / "nyu"
    ids = mirror3d_nyu.mirror3d_ids(ann)[:limit]
    names = nyu.label_names()
    mirror_label = names.index("mirror") + 1
    print(f"== Mirror3D: {len(ids)} ids, NYU label id for 'mirror' = {mirror_label}")
    for off in (-1, 0):
        ious = []
        for i in ids:
            lab = nyu.labels(i + off) == mirror_label
            m = np.array(Image.open(ann / "mirror_instance_mask_precise" / f"{i}.png")) > 0
            ious.append((lab & m).sum() / max((lab | m).sum(), 1))
        print(f"  .mat index = id{off:+d}: median IoU(Mirror3D mask, NYU mirror label) = {np.median(ious):.3f}")

    rng = np.random.default_rng(0)
    H, W = 456, 608
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rows, outside = [], []
    for i in ids:
        s = mirror3d_nyu.load_mirror(nyu, ann, i)
        inst = np.array(Image.open(ann / "mirror_instance_mask_precise" / f"{i}.png"))
        raw_d = nyu.raw(i)
        o = ~s.mask_mirror & (raw_d > 0)
        outside.append(np.median(np.abs(s.depth[o] - raw_d[o])))
        for e in json.load(open(ann / "mirror_plane" / f"{i}.json")):
            m = inst == e["mask_id"]
            a, b, c, d = e["plane"]
            zp = -d / (a * (u - CX) / FX + b * (v - CY) / FY + c) / 1000.0  # plane params in mm
            rv = m & (raw_d > 0)
            rows.append(dict(
                onplane=onplane_frac(s.depth, m, rng),
                implausible=np.mean((s.depth[m] < 0.3) | (s.depth[m] > 15)),
                plane_json_rel=np.median(np.abs(zp[m] - s.depth[m]) / s.depth[m]),
                raw_over_refined=np.median(raw_d[rv] / s.depth[rv]) if rv.sum() > 50 else np.nan,
                raw_valid_frac=rv.sum() / m.sum(),
            ))
    df = pd.DataFrame(rows)
    print(f"  instances: {len(df)}")
    print("  per-instance percentiles [min, p10, p50, p90, max]:")
    for k in df.columns:
        print(f"    {k:17s}", np.round(np.nanpercentile(df[k], [0, 10, 50, 90, 100]), 3).tolist())
    print(f"  outside mirrors, median |refined - raw| per image: max = {np.max(outside):.4f} m")


def booster_checks(raw, limit):
    root = raw / "booster"
    R = root / "train" / "balanced"
    rows = []
    for s in booster.scenes(root)[:limit]:
        cal = booster.read_calib(R / s / "calib_00-02.xml")
        d = np.load(R / s / "disp_00.npy")
        cat = np.array(Image.open(R / s / "mask_cat.png"))
        occ = np.array(Image.open(R / s / "mask_00.png"))
        vv = d > 0
        z = cal["fx"] * cal["baseline_mm"] / d[vv] / 1000
        rows.append(dict(
            scene=s, shape=str(d.shape), f=round(cal["fx"], 1), B_mm=round(cal["baseline_mm"], 2),
            gt_valid=vv.mean(), z_p1=np.percentile(z, 1), z_p50=np.median(z), z_p99=np.percentile(z, 99),
            c1=(cat == 1).mean(), c2=(cat == 2).mean(), c3=(cat == 3).mean(),
            occ0_with_gt=(vv & (occ == 0)).mean(), no_gt_but_occ255=((~vv) & (occ == 255)).mean(),
        ))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(f"== Booster train/balanced: {len(df)} scenes, mask_cat values seen: "
          f"{sorted(set(np.unique(np.concatenate([np.unique(np.array(Image.open(R / s / 'mask_cat.png'))) for s in df.scene]))))}")
    print(df.round(3).to_string(index=False))
    mc = R / "Mirror" / "mask_cls.png"
    if mc.exists():
        cls = np.array(Image.open(mc))
        cat = np.array(Image.open(R / "Mirror" / "mask_cat.png"))
        print("  Mirror/mask_cls.png x mask_cat.png pixel counts:")
        print(pd.crosstab(cls.ravel(), cat.ravel(), rownames=["mask_cls"], colnames=["mask_cat"]).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cpu", help="unused; accepted for CLI uniformity")
    args = ap.parse_args()
    raw = REPO / load_config(args.config)["paths"]["raw"]
    mirror3d_checks(raw, args.limit)
    booster_checks(raw, args.limit)


if __name__ == "__main__":
    main()
