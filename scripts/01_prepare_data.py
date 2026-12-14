"""Phase 1: raw -> data/processed/<dataset>/<sample_id>.npz + index.csv, then sanity sheets.

Datasets: booster (glass), mirror3d_nyu (mirrors), nyu_control (whole-image NYUv2 controls).
Selection rules and every format decision: docs/data_notes.md.

Usage: python scripts/01_prepare_data.py [--dataset all|booster|mirror3d_nyu|nyu_control] [--limit N]
                                         [--overwrite] [--no-sanity]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from depthfail.config import REPO, load_config
from depthfail.data import booster, mirror3d_nyu
from depthfail.data.common import load_sample, resize_sample, save_sample
from depthfail.viz import sanity_sheet

ROWS_PER_SHEET = 8


def jobs(name, cfg, raw, limit):
    """Yield (sample_id, loader_fn) pairs in a fixed, documented order."""
    if name == "booster":
        root = raw / "booster"
        sc = booster.scenes(root)  # rule: every train/balanced scene with GT, one image (im0) per scene
        rng = np.random.default_rng(cfg["subsample"]["seed"])
        if len(sc) > cfg["subsample"]["booster_n"]:
            sc = sorted(rng.choice(sc, cfg["subsample"]["booster_n"], replace=False))
        for s in sc[:limit]:
            yield s, lambda s=s: booster.load_scene(root, s, cfg["booster_masks"])
    elif name in ("mirror3d_nyu", "nyu_control"):
        nyu = mirror3d_nyu.NYUMat(raw / "nyuv2" / "nyu_depth_v2_labeled.mat")
        ann = raw / "mirror3d" / "nyu"
        ids = mirror3d_nyu.mirror3d_ids(ann)
        if name == "mirror3d_nyu":  # rule: all 125 annotated images
            for i in ids[:limit]:
                yield str(i), lambda i=i: mirror3d_nyu.load_mirror(nyu, ann, i)
        else:
            ctrl = mirror3d_nyu.control_indices(nyu, set(ids), cfg["subsample"]["nyu_control_n"], cfg["subsample"]["seed"])
            for i in ctrl[:limit]:
                yield f"nyu{i}", lambda i=i: mirror3d_nyu.load_control(nyu, i)
    else:
        raise ValueError(name)


def index_row(sid, s):
    v = s.depth[s.valid]
    hv = s.hard_mask & s.valid
    row = dict(sample_id=sid, category=s.category, source_id=s.source_id, H=s.depth.shape[0], W=s.depth.shape[1],
               valid_frac=s.valid.mean(), hard_frac=s.hard_mask.mean(), mirror_frac=s.mask_mirror.mean(),
               glass_frac=s.mask_glass.mean(), hard_valid_frac=hv.sum() / max(s.hard_mask.sum(), 1),
               depth_min=v.min() if v.size else np.nan, depth_p50=np.median(v) if v.size else np.nan,
               depth_max=v.max() if v.size else np.nan, fx=s.fx, fy=s.fy, cx=s.cx, cy=s.cy)
    if s.depth_virtual is not None:
        mm = s.mask_mirror & (s.depth_virtual > 0) & s.valid
        row["virtual_valid_frac_in_mirror"] = mm.sum() / max(s.mask_mirror.sum(), 1)
        row["virtual_over_surface_p50"] = np.median(s.depth_virtual[mm] / s.depth[mm]) if mm.sum() else np.nan
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset", default="all", choices=["all", "booster", "mirror3d_nyu", "nyu_control"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cpu", help="unused; accepted for CLI uniformity")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-sanity", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    raw, proc = REPO / cfg["paths"]["raw"], REPO / cfg["paths"]["processed"]
    names = ["booster", "mirror3d_nyu", "nyu_control"] if args.dataset == "all" else [args.dataset]

    for name in names:
        out_dir = proc / name
        done = []
        for sid, load in tqdm(list(jobs(name, cfg, raw, args.limit)), desc=name):
            path = out_dir / f"{sid}.npz"
            if not path.exists() or args.overwrite:
                s = resize_sample(load(), cfg["processing"]["max_side"])
                save_sample(path, s)
            done.append(sid)
        rows = [index_row(sid, load_sample(out_dir / f"{sid}.npz")) for sid in done]
        idx = pd.DataFrame(rows)
        idx.to_csv(out_dir / "index.csv", index=False)
        print(f"{name}: {len(idx)} samples -> {out_dir}")
        print(idx.groupby("category").size().to_string())
        print(idx[["valid_frac", "hard_frac", "depth_min", "depth_p50", "depth_max"]].describe().round(3).to_string())

        if not args.no_sanity:
            fig_dir = REPO / cfg["paths"]["figures"] / "sanity"
            for p in range(0, len(done), ROWS_PER_SHEET):
                chunk = done[p : p + ROWS_PER_SHEET]
                sanity_sheet([load_sample(out_dir / f"{i}.npz") for i in chunk], chunk,
                             fig_dir / f"{name}_{p // ROWS_PER_SHEET:02d}.png", title=f"{name} sheet {p // ROWS_PER_SHEET}")
            print("sanity sheets ->", fig_dir)


if __name__ == "__main__":
    main()
