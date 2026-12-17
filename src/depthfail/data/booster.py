"""Booster (labeled stereo archive, train/balanced, left camera) -> Sample. See docs/data_notes.md.

Verified facts: disp_00.npy float32 HxW (3008x4112) disparity in pixels, 0 = no GT; images rectified;
calib_00-02.xml (OpenCV FileStorage) gives rectified proj_matL (fx = fy = f, cx, cy) and baselineLR in mm;
depth[m] = f * baseline_mm / disp / 1000. mask_cat.png uint8 values 0..3 = increasing transparency/specularity.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .common import Sample


def read_calib(path):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    P = fs.getNode("proj_matL").mat()
    B = float(fs.getNode("baselineLR").real())
    fs.release()
    return {"fx": float(P[0, 0]), "fy": float(P[1, 1]), "cx": float(P[0, 2]), "cy": float(P[1, 2]), "baseline_mm": B}


def scenes(root):
    root = Path(root) / "train" / "balanced"
    return sorted(p.name for p in root.iterdir() if (p / "disp_00.npy").exists() and (p / "camera_00" / "im0.png").exists())


def load_scene(root, scene, mask_cfg) -> Sample:
    d = Path(root) / "train" / "balanced" / scene
    rgb = np.array(Image.open(d / "camera_00" / "im0.png").convert("RGB"))
    disp = np.load(d / "disp_00.npy", allow_pickle=False).astype(np.float32)
    cat = np.array(Image.open(d / "mask_cat.png"))
    occ = np.array(Image.open(d / "mask_00.png"))
    cal = read_calib(d / "calib_00-02.xml")
    assert rgb.shape[:2] == disp.shape == cat.shape == occ.shape, scene
    valid = np.isfinite(disp) & (disp > 0)
    depth = np.zeros_like(disp)
    depth[valid] = cal["fx"] * cal["baseline_mm"] / disp[valid] / 1000.0
    # mask_cls.png exists only for scene "Mirror": value 12 = the mirror, 14 = a clear bottle (both class 3).
    mirror = np.zeros(cat.shape, bool)
    cls_path = d / "mask_cls.png"
    if cls_path.exists():
        mirror = np.isin(np.array(Image.open(cls_path)), mask_cfg.get("mirror_cls_values", [12]))
    glass = np.isin(cat, mask_cfg.get("glass_classes", [3])) & ~mirror
    hard = glass | mirror
    ignore = np.isin(cat, mask_cfg.get("ignore_classes", [])) & ~hard
    valid &= ~ignore
    depth[~valid] = 0
    n_g, n_m = int(glass.sum()), int(mirror.sum())
    category = "control" if n_g + n_m == 0 else ("mirror" if n_m > n_g else "glass")
    return Sample(
        rgb=rgb, depth=depth, valid=valid, hard_mask=hard, mask_mirror=mirror, mask_glass=glass,
        category=category, source_id=f"booster/train/balanced/{scene}/camera_00/im0",
        fx=cal["fx"], fy=cal["fy"], cx=cal["cx"], cy=cal["cy"],
        extras={"ignored_frac": float(ignore.mean()), "occ_valid_frac": float((occ == 255).mean()), "cat_fracs": [float((cat == c).mean()) for c in range(4)]},
    )
