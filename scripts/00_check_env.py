"""Phase 0: environment check. Prints torch/CUDA/VRAM/library versions, then loads each model
(one at a time) and runs it on one 512x384 dummy image, reporting load time, runtime and peak VRAM.

Usage: python scripts/00_check_env.py [--device cuda] [--models dav2 marigold depthpro] [--limit N]
"""
import argparse
import importlib
import time

import numpy as np
import torch

from depthfail.config import load_config
from depthfail.models.base import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--models", nargs="+", default=["dav2", "marigold", "depthpro"])
    ap.add_argument("--limit", type=int, default=None, help="max number of models to test")
    args = ap.parse_args()
    cfg = load_config(args.config)

    print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| available", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU {p.name}, {p.total_memory / 2**30:.2f} GiB")
    for m in ["transformers", "diffusers", "accelerate", "numpy", "scipy", "cv2", "PIL", "h5py",
              "pandas", "matplotlib", "sklearn", "yaml"]:
        print(f"  {m:13s}", getattr(importlib.import_module(m), "__version__", "?"))

    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(384, 512, 3), dtype=np.uint8)  # HxW = 384x512
    names = args.models[: args.limit] if args.limit else args.models
    results = []
    for name in names:
        cuda = args.device.startswith("cuda")
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model = load_model(name, cfg["models"], args.device)
        t_load = time.perf_counter() - t0
        model.predict(rgb)  # warm-up
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.predict(rgb)
        if cuda:
            torch.cuda.synchronize()
        t_run = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else float("nan")
        p = out["pred"]
        assert p.shape == rgb.shape[:2] and p.dtype == np.float32 and np.isfinite(p).all(), name
        print(f"[{name}] load {t_load:.1f}s | predict {t_run:.2f}s | peak VRAM {peak:.2f} GiB | "
              f"pred {p.shape} [{p.min():.3g}, {p.max():.3g}] space={out['space']} "
              f"extras={ {k: (v.shape if hasattr(v, 'shape') else v) for k, v in out['extras'].items()} }")
        results.append((name, t_load, t_run, peak))
        model.unload()
        del model
    print("\nmodel      load_s  predict_s  peak_VRAM_GiB")
    for r in results:
        print(f"{r[0]:9s} {r[1]:7.1f} {r[2]:10.2f} {r[3]:14.2f}")


if __name__ == "__main__":
    main()
