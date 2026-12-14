"""Common predict() interface (contract between models and evaluation; see CLAUDE.md).

predict(rgb uint8 HxWx3) -> {"pred": float32 HxW at input resolution,
                             "space": "disparity" | "affine_depth" | "metric_depth",
                             "extras": {...}}
"""
import gc

import numpy as np
import torch

DTYPES = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}


class DepthModel:
    name: str = ""
    space: str = ""

    def __init__(self, cfg: dict, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        self.dtype = DTYPES[cfg.get("dtype", "fp32")] if device != "cpu" else torch.float32

    def predict(self, rgb: np.ndarray) -> dict:
        raise NotImplementedError

    def meta(self) -> dict:
        return {"name": self.name, "space": self.space, "cfg": self.cfg, "dtype": str(self.dtype)}

    def unload(self):
        for k in list(vars(self)):
            if k not in ("cfg", "device", "dtype"):
                delattr(self, k)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_model(name: str, models_cfg: dict, device: str = "cuda") -> DepthModel:
    cfg = models_cfg[name]
    if name == "dav2":
        from .dav2 import DAV2
        return DAV2(cfg, device)
    if name == "marigold":
        from .marigold import Marigold
        return Marigold(cfg, device)
    if name == "depthpro":
        from .depthpro import DepthPro
        return DepthPro(cfg, device)
    raise ValueError(name)
