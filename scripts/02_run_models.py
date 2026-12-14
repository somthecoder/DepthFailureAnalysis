"""Phase 2/4: cached predictions.

For each model (one at a time on the GPU), every processed sample and every condition:
cache/preds/<model>/<dataset>/<sample_id>__<condition>.npz with keys pred, space and extras_<name>.
Also writes cache/preds/<model>/meta.json. Existing outputs are skipped (resume).

Conditions: clean, dark_k0.3, dark_k0.1, dark_k0.03 (darkening needs src/depthfail/darken.py, Phase 4).

Usage: python scripts/02_run_models.py [--models dav2 marigold depthpro] [--datasets ...]
                                       [--conditions clean] [--limit N] [--device cuda] [--overwrite]
"""
import argparse
import importlib
import json
import random
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from depthfail.config import REPO, load_config
from depthfail.data.common import load_sample
from depthfail.models.base import load_model

DATASETS = ["booster", "mirror3d_nyu", "nyu_control"]


def condition_rgb(rgb, condition, dataset, sample_id, cfg):
    if condition == "clean":
        return rgb
    if not condition.startswith("dark_k"):
        raise ValueError(condition)
    from depthfail.darken import darken  # Phase 4

    k = float(condition[len("dark_k"):])
    d = cfg["darken"]
    # fixed per image and level, identical for every model; crc32 is stable across runs (unlike hash())
    seed = zlib.crc32(f"{d['seed']}/{dataset}/{sample_id}/{condition}".encode())
    return darken(rgb, k, seed, full_well=d["full_well"], read_noise=d["read_noise"], gain=d["gain"])


def save_pred(path, out):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrs = {"pred": out["pred"].astype(np.float32), "space": np.array(out["space"])}
    for k, v in out["extras"].items():
        arrs[f"extras_{k}"] = np.asarray(v, dtype=np.float32)
    tmp = str(path) + ".tmp.npz"
    np.savez_compressed(tmp, **arrs)
    Path(tmp).replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="+", default=["dav2", "marigold", "depthpro"])
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--conditions", nargs="+", default=["clean"])
    ap.add_argument("--limit", type=int, default=None, help="max samples per dataset")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    proc, cache = REPO / cfg["paths"]["processed"], REPO / cfg["paths"]["cache"]

    work = []  # (dataset, global index for the darkening seed, sample_id)
    for ds in args.datasets:
        ids = pd.read_csv(proc / ds / "index.csv", dtype={"sample_id": str}).sample_id.tolist()
        work += [(ds, i, sid) for i, sid in enumerate(ids[: args.limit])]

    for name in args.models:
        todo = [(ds, i, sid, c) for ds, i, sid in work for c in args.conditions
                if args.overwrite or not (cache / name / ds / f"{sid}__{c}.npz").exists()]
        print(f"[{name}] {len(todo)} predictions to run ({len(work) * len(args.conditions) - len(todo)} cached)")
        if not todo:
            continue
        random.seed(0), np.random.seed(0), torch.manual_seed(0)
        model = load_model(name, cfg["models"], args.device)
        meta = model.meta() | {
            "versions": {m: importlib.import_module(m).__version__ for m in ("torch", "transformers", "diffusers")},
            "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
        }
        (cache / name).mkdir(parents=True, exist_ok=True)
        (cache / name / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        t0 = time.perf_counter()
        for ds, i, sid, c in tqdm(todo, desc=name):
            s = load_sample(proc / ds / f"{sid}.npz")
            out = model.predict(condition_rgb(s.rgb, c, ds, sid, cfg))
            assert out["pred"].shape == s.depth.shape and np.isfinite(out["pred"]).all(), (name, ds, sid, c)
            save_pred(cache / name / ds / f"{sid}__{c}.npz", out)
        dt = time.perf_counter() - t0
        print(f"[{name}] {len(todo)} predictions in {dt:.0f}s ({dt / len(todo):.2f}s each)")
        model.unload()
        del model


if __name__ == "__main__":
    main()
