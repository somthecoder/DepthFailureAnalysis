import numpy as np
import torch
from PIL import Image
from transformers import DepthProForDepthEstimation, DepthProImageProcessor

from .base import DepthModel


class DepthPro(DepthModel):
    name = "depthpro"
    space = "metric_depth"  # meters (verify empirically, Phase 2)

    def __init__(self, cfg, device="cuda"):
        super().__init__(cfg, device)
        self.processor = DepthProImageProcessor.from_pretrained(cfg["id"])
        self.model = DepthProForDepthEstimation.from_pretrained(cfg["id"], dtype=self.dtype)
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict(self, rgb):
        H, W = rgb.shape[:2]
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
        inputs = {k: v.to(self.device, self.dtype) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        post = self.processor.post_process_depth_estimation(outputs, target_sizes=[(H, W)])[0]
        extras = {k: float(post[k]) for k in ("focal_length", "field_of_view") if post.get(k) is not None}
        pred = post["predicted_depth"].float().cpu().numpy().astype(np.float32)
        return {"pred": pred, "space": self.space, "extras": extras}
