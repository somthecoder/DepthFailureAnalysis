"""Processed sample format: the contract between data and models/eval (see CLAUDE.md).

One .npz per image at data/processed/<dataset>/<sample_id>.npz, plus index.csv per dataset.
"""
from dataclasses import dataclass, field, fields
from pathlib import Path

import cv2
import numpy as np

CATEGORIES = ("mirror", "glass", "control")
OPTIONAL_FLOATS = ("fx", "fy", "cx", "cy")


@dataclass
class Sample:
    rgb: np.ndarray            # uint8 HxWx3
    depth: np.ndarray          # float32 HxW, meters, surface GT, 0 = invalid
    valid: np.ndarray          # bool HxW
    hard_mask: np.ndarray      # bool HxW
    mask_mirror: np.ndarray    # bool HxW
    mask_glass: np.ndarray     # bool HxW
    category: str
    source_id: str
    depth_virtual: np.ndarray | None = None   # float32 HxW, meters, 0 = unknown
    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None
    extras: dict = field(default_factory=dict)  # not saved; loader-side bookkeeping only

    def validate(self):
        H, W = self.depth.shape
        assert self.rgb.shape == (H, W, 3) and self.rgb.dtype == np.uint8
        assert self.depth.dtype == np.float32
        for k in ("valid", "hard_mask", "mask_mirror", "mask_glass"):
            a = getattr(self, k)
            assert a.shape == (H, W) and a.dtype == bool, k
        assert not (self.valid & (self.depth <= 0)).any(), "valid pixel with depth <= 0"
        assert ((self.mask_mirror | self.mask_glass) <= self.hard_mask).all()
        assert self.category in CATEGORIES, self.category
        if self.depth_virtual is not None:
            assert self.depth_virtual.shape == (H, W) and self.depth_virtual.dtype == np.float32


def save_sample(path, s: Sample):
    s.validate()
    d = {f.name: getattr(s, f.name) for f in fields(s) if f.name != "extras"}
    d = {k: v for k, v in d.items() if v is not None}
    d["category"] = np.array(s.category)
    d["source_id"] = np.array(s.source_id)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp.npz"
    np.savez_compressed(tmp, **d)
    Path(tmp).replace(path)


def load_sample(path) -> Sample:
    with np.load(path) as z:
        kw = {k: z[k] for k in z.files}
    kw["category"] = str(kw["category"])
    kw["source_id"] = str(kw["source_id"])
    for k in OPTIONAL_FLOATS:
        if k in kw:
            kw[k] = float(kw[k])
    return Sample(**kw)


def resize_sample(s: Sample, max_side: int) -> Sample:
    """Long side <= max_side. RGB: area; depth and masks: nearest. Intrinsics scaled."""
    H, W = s.depth.shape
    scale = min(1.0, max_side / max(H, W))
    if scale == 1.0:
        return s
    w, h = round(W * scale), round(H * scale)
    sx, sy = w / W, h / H
    near = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST)
    boolnear = lambda a: near(a.astype(np.uint8)).astype(bool)
    out = Sample(
        rgb=cv2.resize(s.rgb, (w, h), interpolation=cv2.INTER_AREA),
        depth=near(s.depth),
        valid=boolnear(s.valid),
        hard_mask=boolnear(s.hard_mask),
        mask_mirror=boolnear(s.mask_mirror),
        mask_glass=boolnear(s.mask_glass),
        category=s.category,
        source_id=s.source_id,
        depth_virtual=None if s.depth_virtual is None else near(s.depth_virtual),
        extras=s.extras,
    )
    # pixel-centre convention: x' = (x + 0.5) * s - 0.5
    if s.fx is not None:
        out.fx, out.fy = s.fx * sx, s.fy * sy
        out.cx, out.cy = (s.cx + 0.5) * sx - 0.5, (s.cy + 0.5) * sy - 0.5
    return out
