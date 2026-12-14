# Results log

## Checkpoint: Phases 0 and 1 (2026-12-13)

### Phase 0: environment
- Conda prefix env `./.venv`, Python 3.11, torch 2.14.1+cu126, transformers 5.27.1, diffusers 0.43.0 (all pins in
  `requirements.txt`). GPU: RTX 4060 Laptop, 7.62 GiB visible to torch.
- `python scripts/00_check_env.py --device cuda`, with one random 512×384 image, weights already cached, fp16:

| model | load (s) | predict (s) | peak VRAM (GiB) | output |
|---|---|---|---|---|
| dav2 (Depth-Anything-V2-Large-hf) | 1.7 | 0.06 | 0.86 | 384×512, space `disparity` |
| marigold (marigold-depth-v1-1, ensemble 5) | 1.7 | 3.62 | 3.44 | 384×512 + uncertainty map, space `affine_depth` |
| depthpro (DepthPro-hf) | 2.1 | 1.04 | 3.67 | 384×512 + focal_length, field_of_view, space `metric_depth` |

  The first run, which included the weight downloads, took 222 s, 572 s and 332 s to load. The output spaces are those in the CLAUDE.md
  table and are **not verified yet** (that is Phase 2, on real images).

### Phase 1: data
- Downloads: Mirror3D `nyu.zip` (8.5 MB), NYUv2 `nyu_depth_v2_labeled.mat` (2.97 GB), and a Booster subset from the stereo
  labeled archive (1.74 GB of 19.26 GB, by HTTP range requests). Details and reasons: `docs/data_notes.md`.
- Processed (`python scripts/01_prepare_data.py`; counts from `data/processed/*/index.csv`):

| dataset | samples | categories | resolution |
|---|---|---|---|
| `booster` | 38 | glass 23, control 14, mirror 1 | 1024×749 |
| `mirror3d_nyu` | 125 | mirror 125 | 608×456 |
| `nyu_control` | 20 | control 20 | 608×456 |

- Verified (`python scripts/inspect_raw.py` → `results/data_inspection.txt`):
  - Mirror3D id = 0-based `.mat` index (median IoU with NYU's mirror label: 0.854, against 0.000 for id−1).
  - Refined mirror depth is planar (fraction on a 1% plane fit, per instance: min 0.95, median 1.00) and agrees with the plane
    JSON (median relative difference 0.008). Raw/refined inside mirrors has median 1.74, so the raw sensor sees the reflection.
  - Booster: disparity → depth with per-scene f and baseline gives p1 to p99 depths of 0.44 to 4.3 m.
  - `pytest tests/` passes (3 tests on the Sample format: round trip, resize and intrinsics).
- Sanity sheets: `figures/sanity/{booster,mirror3d_nyu,nyu_control}_NN.png` (24 sheets). I spot-checked booster 0 and 2,
  mirror3d 0 and 9, and control 0. Masks line up with the objects and GT edges line up with the RGB. The team skimmed all 24 on 2026-12-13 and found no problems.

### Decisions (2026-12-13)
1. Booster's "monocular split" has no GT, so we use the left camera of the labeled stereo archive.
2. All 38 Booster GT scenes are used (one GT map per scene). That is every scene with GT, below the 40 to 60 cap.
3. Booster `mask_cat` is a 0 to 3 difficulty scale. Glass = class 3, mirror = `mask_cls == 12` (one scene), class 2 is
   removed from GT, class 1 stays in `rest`. Reasons: `docs/data_notes.md`.

### Still open
- Booster has only one mirror scene, so the mirror analysis rests on Mirror3D.
- Mirror3D: 10 of 125 images have no valid raw (virtual) depth in the mirror, so they can't contribute to the reflection rate.

### Reproduce
```
conda create -y -p ./.venv python=3.11
./.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
./.venv/bin/pip install -e .
./.venv/bin/python scripts/00_check_env.py --device cuda
mkdir -p data/raw/mirror3d data/raw/nyuv2
curl -o data/raw/mirror3d/nyu.zip https://aspis.cmpt.sfu.ca/projects/mirrors/mirror3d_zip_release/nyu.zip
(cd data/raw/mirror3d && unzip nyu.zip)
curl -o data/raw/nyuv2/nyu_depth_v2_labeled.mat http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
./.venv/bin/python scripts/download_booster_subset.py --out data/raw/booster --workers 8
./.venv/bin/python scripts/inspect_raw.py > results/data_inspection.txt
./.venv/bin/python scripts/01_prepare_data.py            # all datasets + figures/sanity/
./.venv/bin/python -m pytest -q tests
```

## Checkpoint: Phase 2, cached clean predictions (2026-12-13)

- `python scripts/02_run_models.py --limit 5`, then `python scripts/02b_verify_spaces.py --limit 5`: all three output
  spaces matched the CLAUDE.md table on 15 images. Then a full clean run: `python scripts/02_run_models.py`.
- 183 clean predictions per model (38 booster + 125 mirror3d_nyu + 20 nyu_control) in
  `cache/preds/<model>/<dataset>/<id>__clean.npz`, with `meta.json` per model. Runtime on the RTX 4060 (from the run log):
  dav2 0.16 s/image, marigold 4.89 s/image (ensemble 5, fp16), depthpro 1.15 s/image.
- Output spaces verified on all 183 images (`results/output_space_check.csv`, table in `docs/data_notes.md`):
  dav2 = disparity, marigold = affine depth, depthpro = metric depth, each in 100% of images. Depth Pro's raw scale:
  median pred/GT 1.149 on booster, 0.994 on mirror3d_nyu, 1.024 on nyu_control.
- Not done yet: darkened conditions (Phase 4, needs `darken.py`).

### Reproduce
```
./.venv/bin/python scripts/02_run_models.py --device cuda          # resumable; --limit 5 for a smoke test
./.venv/bin/python scripts/02b_verify_spaces.py
```
