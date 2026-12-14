"""Phase 2: verify each model's output space empirically from cached clean predictions.

Per image, over valid pixels outside the dilated hard mask: Pearson r of the raw prediction with GT depth and with
1/GT. Disparity outputs should have r(pred, 1/GT) > 0 and r(pred, GT) < 0; depth outputs the opposite.
For metric outputs we also report median(pred / GT) (1.0 = correct absolute scale).
Writes results/output_space_check.csv and prints a per-model summary.

Usage: python scripts/02b_verify_spaces.py [--datasets ...] [--limit N]
"""
import argparse

import cv2
import numpy as np
import pandas as pd

from depthfail.config import REPO, load_config
from depthfail.data.common import load_sample

EXPECTED = {"disparity": "1/GT", "affine_depth": "GT", "metric_depth": "GT"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="+", default=["dav2", "marigold", "depthpro"])
    ap.add_argument("--datasets", nargs="+", default=["booster", "mirror3d_nyu", "nyu_control"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cpu", help="unused; accepted for CLI uniformity")
    args = ap.parse_args()
    cfg = load_config(args.config)
    proc, cache = REPO / cfg["paths"]["processed"], REPO / cfg["paths"]["cache"]
    r = cfg["align"]["exclude_dilate_px"]
    kernel = np.ones((2 * r + 1, 2 * r + 1), np.uint8)

    rows = []
    for ds in args.datasets:
        ids = pd.read_csv(proc / ds / "index.csv", dtype={"sample_id": str}).sample_id.tolist()[: args.limit]
        for sid in ids:
            s = load_sample(proc / ds / f"{sid}.npz")
            fit = s.valid & ~cv2.dilate(s.hard_mask.astype(np.uint8), kernel).astype(bool)
            g = s.depth[fit].astype(np.float64)
            for m in args.models:
                f = cache / m / ds / f"{sid}__clean.npz"
                if not f.exists():
                    continue
                with np.load(f) as z:
                    p = z["pred"][fit].astype(np.float64)
                    space = str(z["space"])
                rows.append(dict(dataset=ds, sample_id=sid, model=m, space=space, n=len(g),
                                 r_gt=np.corrcoef(p, g)[0, 1], r_inv_gt=np.corrcoef(p, 1 / g)[0, 1],
                                 median_pred_over_gt=np.median(p / g)))
    df = pd.DataFrame(rows)
    out = REPO / cfg["paths"]["results"] / "output_space_check.csv"
    df.to_csv(out, index=False)
    summ = df.groupby(["model", "space", "dataset"]).agg(
        n_images=("sample_id", "size"), r_gt_median=("r_gt", "median"), r_inv_gt_median=("r_inv_gt", "median"),
        frac_imgs_r_inv_gt_gt_r_gt=("r_inv_gt", lambda x: np.mean(x.values > df.loc[x.index, "r_gt"].values)),
        median_pred_over_gt=("median_pred_over_gt", "median"))
    print(summ.round(3).to_string())
    for m, d in df.groupby("model"):
        space = d.space.iloc[0]
        better = "1/GT" if (d.r_inv_gt > d.r_gt).mean() > 0.5 else "GT"
        verdict = "OK" if better == EXPECTED[space] else "CONTRADICTS TABLE"
        print(f"{m}: declared {space}; raw prediction correlates better with {better} in "
              f"{max((d.r_inv_gt > d.r_gt).mean(), (d.r_gt >= d.r_inv_gt).mean()):.0%} of {len(d)} images -> {verdict}")
    print("->", out)


if __name__ == "__main__":
    main()
