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

## Checkpoint: Phase 3, minimum goal (2026-12-13)

Code: `src/depthfail/align.py`, `src/depthfail/metrics.py`, `scripts/03_evaluate.py`, `scripts/05_figures.py` (figures 2 and 3).
`pytest tests/`: 12 passed, including the 5 alignment and metric tests from CLAUDE.md.

- `python scripts/03_evaluate.py`: 53,460 rows in `results/metrics.csv`, 0 samples skipped (`results/eval_skipped.csv`).
  Summaries: `results/summary.csv`, `results/summary.md`, `results/hypothesis_H1.csv`, `results/hypothesis_H2.csv`.
- Decision rules for H1 and H2 (added in this phase, before any full results were computed; the hypotheses themselves are unchanged):
  H1 is supported if, for all three models, the lower end of the 95% CI of the ratio of means AbsRel(hard_interior)/AbsRel(rest) is ≥ 2;
  not supported if any model's upper end is < 2; otherwise inconclusive. H2 uses the same rule on
  behind_rate/(behind_rate + infront_rate) inside mirrors, against 0.5.

Results, clean, `fit_outside` (numbers from `results/summary.md` and `results/hypothesis_H*.csv`):

| | dav2 | marigold | depthpro |
|---|---|---|---|
| Mirrors (Mirror3D, 124 images): AbsRel inside / rest | 0.134 / 0.033 | 0.100 / 0.041 | 0.151 / 0.033 |
| H1 ratio [95% CI] | 4.12 [2.63, 5.98] | 2.42 [1.68, 3.34] | 4.67 [3.26, 6.27] |
| Glass (Booster, 23 images): AbsRel inside / rest | 0.197 / 0.022 | 0.187 / 0.033 | 0.028 / 0.020 |
| H1 ratio [95% CI] | 9.15 [3.26, 18.64] | 5.66 [1.33, 14.59] | 1.45 [0.97, 2.02] |
| Mirrors: behind / in-front rate | 0.095 / 0.002 | 0.047 / 0.020 | 0.139 / 0.002 |
| H2 behind share [95% CI] | 0.98 [0.93, 1.00] | 0.70 [0.41, 0.96] | 0.99 [0.96, 1.00] |
| Mirrors: reflection rate (95 images with sensor depth) | 0.113 | 0.066 | 0.182 |

- **H1, mirrors: inconclusive.** All three point estimates are ≥ 2, but Marigold's CI lower end is 1.68.
- **H1, glass: inconclusive.** Depth Pro's ratio is 1.45 [0.97, 2.02]: Depth Pro is barely worse on glass than elsewhere,
  while the other two are 5 to 9 times worse.
- **H2, mirrors: inconclusive.** When Depth Anything and Depth Pro are wrong in a mirror, it is almost always "too deep"
  (share 0.98 and 0.99), but Marigold's CI reaches 0.41. Note that wrong pixels are a minority overall: only 5% to 14% of
  mirror pixels are more than 25% behind the surface, and only 7% to 18% of eligible pixels are closer to the reflection than to the mirror.
- The glass results have a heavy tail. The two window scenes (Bedroom, Fridge) have hard_interior AbsRel of 0.40 to 2.5 for
  Depth Anything and Marigold, against 0.005 to 0.009 for Depth Pro. A visual check of Bedroom confirms that Depth Anything and Marigold predict
  the trees outside the window (median 7.4 m and 8.1 m), while Depth Pro predicts the pane (1.95 m vs GT 1.94 m).
- Depth Pro raw (`none`): mirrors H1 2.31 [1.73, 2.96]; glass H1 1.01 [0.94, 1.09]; its overall raw AbsRel on Booster is
  about 0.28 (scale error, see Phase 2).
- Figures: `figures/fig2_error_by_region.{png,pdf}`, `figures/fig3_behind_surface.{png,pdf}`.

### Reproduce
```
./.venv/bin/python -m pytest -q tests
./.venv/bin/python scripts/03_evaluate.py --overwrite
./.venv/bin/python scripts/05_figures.py --figs 2 3
```

## Checkpoint: Phase 4, low light (2026-12-13)

- `src/depthfail/darken.py` (the CLAUDE.md formula; simplified sensor model, see `docs/data_notes.md`), with 5 tests
  (`tests/test_darken.py`; 17/17 tests pass). All 183 images were darkened at k = 0.3, 0.1 and 0.03 (no subset needed).
- `python scripts/02_run_models.py --conditions dark_k0.3 dark_k0.1 dark_k0.03`: 549 predictions per model, 0 errors.
  Runtime: dav2 125 s, marigold 2720 s, depthpro 678 s.
- `python scripts/03_evaluate.py --overwrite`: 222,620 rows, 0 skipped. Clean results unchanged (the H1/H2 CSV diff only adds
  dark-condition rows). New: Marigold mean ensemble uncertainty per region (metric `uncertainty`, in Marigold's raw units) and pooled
  per-dataset rows (`category = all`) in `summary.csv`.
- H3 decision rule (fixed before the low-light results existed): see `results/summary.md` ("Low light"). Every step
  clean → 0.3 → 0.1 → 0.03 must have a mean per-image AbsRel increase > 0 for every model and dataset, and Marigold's uncertainty
  must also rise at every step. Not supported if any step has its CI entirely below 0.

Whole-image AbsRel (`fit_outside`), clean → k0.03 (`results/summary.md`):

| dataset | dav2 | marigold | depthpro | Marigold uncertainty |
|---|---|---|---|---|
| booster (38) | 0.036 → 0.080 | 0.049 → 0.082 | 0.022 → 0.055 | 0.010 → 0.027 |
| mirror3d_nyu (125) | 0.063 → 0.085 | 0.060 → 0.085 | 0.066 → 0.076 | 0.009 → 0.015 |
| nyu_control (20) | 0.036 → 0.050 | 0.049 → 0.074 | 0.039 → 0.047 | 0.007 → 0.013 |

- **H3: inconclusive.** Error is higher at k = 0.03 than clean for every model and dataset, and Marigold's uncertainty rises at
  every step in all three datasets. But 3 of the 27 steps are flat or slightly negative:
  mirror3d_nyu dav2 0.1 → 0.03 (−0.0000 [−0.0095, 0.0071]), nyu_control depthpro clean → 0.3 (−0.0000 [−0.0015, 0.0017]),
  booster marigold 0.3 → 0.1 (−0.0073 [−0.0647, 0.0365]). None is significantly negative, so the rule gives "inconclusive", not "not supported".
- Effects are modest: at k = 0.03 (3% of the photons) whole-image AbsRel grows by 0.01 to 0.04. Most of the increase for
  dav2 and marigold happens in the darkest step, or (Booster, marigold) in the first step, with a wide CI.
- Figures: `figures/fig4_low_light.{png,pdf}`, `figures/fig4_examples.{png,pdf}`.

### Reproduce
```
./.venv/bin/python -m pytest -q tests
./.venv/bin/python scripts/02_run_models.py --conditions dark_k0.3 dark_k0.1 dark_k0.03 --device cuda
./.venv/bin/python scripts/03_evaluate.py --overwrite
./.venv/bin/python scripts/05_figures.py --figs 2 3 4
```
