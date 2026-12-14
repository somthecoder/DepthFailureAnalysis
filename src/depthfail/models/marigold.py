import numpy as np
import torch
from diffusers import MarigoldDepthPipeline
from PIL import Image

from .base import DepthModel


class Marigold(DepthModel):
    name = "marigold"
    space = "affine_depth"  # affine-invariant depth, bigger = farther (verify empirically, Phase 2)

    def __init__(self, cfg, device="cuda"):
        super().__init__(cfg, device)
        kw = {"variant": "fp16"} if self.dtype == torch.float16 else {}
        self.pipe = MarigoldDepthPipeline.from_pretrained(cfg["id"], torch_dtype=self.dtype, **kw).to(device)
        self.pipe.set_progress_bar_config(disable=True)

    @torch.inference_mode()
    def predict(self, rgb):
        gen = torch.Generator(device=self.device).manual_seed(int(self.cfg.get("seed", 0)))
        out = self.pipe(
            Image.fromarray(rgb),
            ensemble_size=int(self.cfg.get("ensemble_size", 5)),
            output_uncertainty=True,
            generator=gen,
            output_type="np",
        )  # steps/resolution: checkpoint defaults; match_input_resolution=True by default
        pred = np.asarray(out.prediction, dtype=np.float32).reshape(rgb.shape[:2])
        unc = np.asarray(out.uncertainty, dtype=np.float32).reshape(rgb.shape[:2])
        return {"pred": pred, "space": self.space, "extras": {"uncertainty": unc}}
