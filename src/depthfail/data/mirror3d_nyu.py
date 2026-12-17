"""Mirror3D (NYUv2 subset) + NYUv2 labeled .mat -> Sample. Findings behind every choice: docs/data_notes.md.

Key facts (all verified on the data, see data_notes):
- Mirror3D sample id i  <->  0-based index i into nyu_depth_v2_labeled.mat (NOT i-1).
- Mirror3D frames are the .mat frames center-cropped to 608x456: rows 12:468, cols 16:624.
- .mat arrays are stored transposed: images (N,3,W,H), depths/rawDepths (N,W,H), float32 meters.
- refined surface depth [mm] = (uint16(depths*1000) + delta_depth_precise) mod 2**16
  (uint16 wraparound encodes negative deltas, exactly as Mirror3D's gen_refinedD_from_delta.py).
- `depths` is hole-filled (colorized). Outside mirrors we therefore only trust pixels where rawDepths > 0.
"""
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from .common import Sample

CROP = (slice(12, 468), slice(16, 624))
# NYUv2 toolbox camera_params.m (RGB camera), shifted by the crop offset.
FX, FY, CX, CY = 5.1885790117450188e02, 5.1946961112127485e02, 3.2558244941119034e02 - 16, 2.5373616633400465e02 - 12
CONTROL_EXCLUDE_WORDS = ("mirror", "window", "glass", "reflection")


class NYUMat:
    def __init__(self, mat_path):
        self.f = h5py.File(mat_path, "r")

    def rgb(self, idx):
        return np.ascontiguousarray(np.array(self.f["images"][idx]).transpose(2, 1, 0)[CROP])

    def filled(self, idx):
        return np.array(self.f["depths"][idx]).T[CROP]

    def raw(self, idx):
        return np.array(self.f["rawDepths"][idx]).T[CROP]

    def labels(self, idx):
        return np.array(self.f["labels"][idx]).T[CROP]

    def label_names(self):
        return ["".join(chr(c) for c in self.f[r][:].flatten()) for r in self.f["names"][0]]


def mirror3d_ids(ann_dir):
    return sorted(int(p.stem) for p in Path(ann_dir, "mirror_plane").glob("*.json"))


def load_mirror(nyu: NYUMat, ann_dir, sid: int, mask_version="precise") -> Sample:
    ann = Path(ann_dir)
    inst = np.array(Image.open(ann / f"mirror_instance_mask_{mask_version}" / f"{sid}.png"))
    delta = np.array(Image.open(ann / f"delta_depth_{mask_version}" / f"{sid}.png")).astype(np.int64)
    filled, raw = nyu.filled(sid), nyu.raw(sid)
    refined_mm = (np.uint16(filled * 1000).astype(np.int64) + delta) % 65536
    depth = (refined_mm / 1000.0).astype(np.float32)
    mirror = inst > 0
    valid = np.where(mirror, depth > 0, (raw > 0) & (depth > 0))
    depth = np.where(valid, depth, 0).astype(np.float32)
    virtual = np.where(mirror & (raw > 0), raw, 0).astype(np.float32)
    return Sample(
        rgb=nyu.rgb(sid), depth=depth, valid=valid, hard_mask=mirror.copy(), mask_mirror=mirror,
        mask_glass=np.zeros_like(mirror), category="mirror", source_id=f"mirror3d_nyu/{sid}",
        depth_virtual=virtual, fx=FX, fy=FY, cx=CX, cy=CY,
        extras={"n_instances": int(len(np.unique(inst)) - 1)},
    )


def control_indices(nyu: NYUMat, exclude_ids, n, seed):
    """n random .mat indices whose labels contain no mirror/window/glass/reflection class."""
    names = nyu.label_names()
    bad = np.array([j + 1 for j, nm in enumerate(names) if any(w in nm for w in CONTROL_EXCLUDE_WORDS)])
    rng = np.random.default_rng(seed)
    order = rng.permutation(nyu.f["labels"].shape[0])
    out = []
    for idx in order:
        if int(idx) in exclude_ids:
            continue
        if np.isin(nyu.labels(idx), bad).any():
            continue
        out.append(int(idx))
        if len(out) == n:
            break
    return out


def load_control(nyu: NYUMat, idx: int) -> Sample:
    raw = nyu.raw(idx)
    valid = raw > 0
    z = np.zeros(raw.shape, bool)
    return Sample(
        rgb=nyu.rgb(idx), depth=np.where(valid, raw, 0).astype(np.float32), valid=valid,
        hard_mask=z, mask_mirror=z.copy(), mask_glass=z.copy(), category="control",
        source_id=f"nyuv2_labeled/{idx}", fx=FX, fy=FY, cx=CX, cy=CY,
    )
