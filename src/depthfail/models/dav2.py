import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from .base import DepthModel


class DAV2(DepthModel):
    name = "dav2"
    space = "disparity"  # relative inverse depth, bigger = closer (verify empirically, Phase 2)

    def __init__(self, cfg, device="cuda"):
        super().__init__(cfg, device)
        self.processor = AutoImageProcessor.from_pretrained(cfg["id"])
        self.model = AutoModelForDepthEstimation.from_pretrained(cfg["id"], dtype=self.dtype)
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict(self, rgb):
        H, W = rgb.shape[:2]
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
        inputs = {k: v.to(self.device, self.dtype) for k, v in inputs.items()}
        out = self.model(**inputs).predicted_depth  # (1, h, w)
        out = F.interpolate(out[:, None].float(), size=(H, W), mode="bicubic", align_corners=False)
        return {"pred": out[0, 0].cpu().numpy().astype(np.float32), "space": self.space, "extras": {}}
