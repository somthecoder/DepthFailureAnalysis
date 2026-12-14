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

## Phase 5: H4 decision rule (written 2026-12-14, before any disagreement result was computed)

- Disagreement D: per-pixel std of log depth across Depth Pro (the reference) and Depth Anything / Marigold aligned to it on all
  pixels (no GT). The target is each model's bad pixels: max(p/g, g/p) > 1.25 for the GT-aligned (`fit_outside`) prediction, valid pixels only.
- AUROC is computed per image over one region, then averaged over images with a 95% bootstrap CI over images. An image is left out
  of a region if that region has fewer than 20 bad or fewer than 20 good pixels.
- "Under low light" = all 183 images pooled, condition `dark_k0.03`, region `whole`.
  "On mirrors" = Mirror3D, condition `clean`, region `mirror_interior` (pixels inside mirrors).
- **H4 supported** if, for all three target models, the low-light AUROC CI lower bound is > 0.7 AND the mirror AUROC CI upper bound
  is < 0.7. **Not supported** if any model's low-light CI upper bound is < 0.7 or any model's mirror CI lower bound is > 0.7.
  Otherwise **inconclusive**. Marigold's uncertainty U is reported alongside but is not part of the H4 verdict (H4 is about disagreement).

## Checkpoint: Phase 5, disagreement and uncertainty as error flags (2026-12-14)

- `src/depthfail/disagreement.py`: the disagreement map D (uses no GT), our own AUROC (Mann-Whitney, ties averaged), ROC at fixed FPRs,
  sparsification and AUSE. 5 tests (`tests/test_disagreement.py`, including AUROC against sklearn on tied scores); 22/22 tests pass.
- `python scripts/04_disagreement.py`: 183 images × 4 conditions, 0 skipped, 79 s on CPU (6 workers). Outputs: `results/disagreement.csv`
  (per image), `results/disagreement_summary.csv`, `results/disagreement_curves.csv`, `results/hypothesis_H4.csv`, `results/disagreement.md`.
- Config addition: `disagreement: {min_class_pixels: 20, ...}` in `configs/default.yaml`.

AUROC of D for each model's bad pixels, mean over images [95% CI] (`results/disagreement.md`):

| | dav2 | marigold | depthpro |
|---|---|---|---|
| all images, whole, clean | 0.802 [0.780, 0.827] | 0.827 [0.801, 0.852] | 0.809 [0.783, 0.834] |
| all images, whole, k = 0.03 (H4 low light) | 0.746 [0.716, 0.772] | 0.827 [0.802, 0.853] | 0.758 [0.729, 0.784] |
| Mirror3D, inside mirrors, clean (H4 mirrors) | 0.767 [0.645, 0.866] (n=23) | 0.664 [0.492, 0.808] (n=13) | 0.794 [0.682, 0.887] (n=29) |
| Booster, inside glass, clean | 0.909 [0.817, 0.979] (n=10) | 0.976 [0.943, 0.996] (n=7) | 0.675 [0.515, 0.836] (n=2) |

- **H4: inconclusive.** The low-light part holds: all three CI lower bounds are above 0.7 (0.716, 0.802, 0.729). The mirror part
  does not: disagreement flags bad mirror pixels about as well as anywhere else (0.77 and 0.79 for dav2 and depthpro), but the CIs are wide
  and include 0.7, so the result is neither "poorly" nor clearly "well". Only images with ≥ 20 bad mirror pixels count (13 to 29 of 125).
- Contrary to the premise of H4, disagreement does **not** get better under low light: whole-image AUROC is highest on clean images and
  drops slightly at k = 0.03 for dav2 and depthpro (Marigold flat). It already passes 0.7 on clean images.
- Mean D is higher inside mirrors than in the rest of the image (Mirror3D clean: 0.042 [0.036, 0.049] vs 0.029 [0.025, 0.032];
  `results/disagreement_summary.csv`, metric `mean_signal`), so the models do not simply agree inside mirrors.
- Marigold's own uncertainty U is a weaker flag than D: whole-image AUROC 0.745 clean and 0.683 at k = 0.03, and 0.536 [0.414, 0.664]
  inside mirrors (chance level). Inside Booster glass it works (0.908, n = 7).
- Sparsification (AUSE, all images, whole, lower is better): D beats a random ordering for every model and condition, e.g. Marigold
  clean D 0.0191 vs random 0.0316; at k = 0.03, D 0.0200 vs U 0.0354.
- Caveats: Depth Pro is both the reference for D and one of the targets. The Booster glass and in-mirror numbers rest on 2 to 29 images.
- Figures: `figures/fig5_disagreement.{png,pdf}` (ROC, sparsification, AUROC vs light, AUROC by region), `figures/fig5_examples.{png,pdf}`.

### Reproduce
```
./.venv/bin/python -m pytest -q tests
./.venv/bin/python scripts/04_disagreement.py --workers 6
./.venv/bin/python scripts/05_figures.py --figs 5
```

## Checkpoint: Phase 6, figure 1 and final summary (2026-12-14)

### Figure 1 selection rule (fixed in code, `select_fig1` in `scripts/05_figures.py`)
For mirrors (Mirror3D, 124 images with a hard_interior of ≥ 200 px) and glass (Booster glass scenes, 23), rank images by the
behind-surface rate in hard_interior, averaged over the three models (clean, `fit_outside`). Ties are broken by the mean
hard_interior AbsRel, then by sample id. Many images have a rate of exactly 0 (most mirror images, half of the glass scenes),
so the tie-break decides the median and lowest picks. Take the highest, the median ((n−1)//2) and the lowest of each ranking.
Selected: Mirror3D 739 / 510 / 1110 and Booster Bedroom / Washer / Microwave (`figures/fig1_qualitative.{png,pdf}`).
- Mirror3D 739 (behind 0.91): all three models put the large bathroom mirror at the depth of the reflected room.
- Booster Bedroom (behind 0.58): Depth Anything and Marigold see through the window; Depth Pro predicts the pane.
- The median and lowest rows show the common case: no visible failure inside small mirrors or glass.

Change in this phase: PDFs are now saved without a creation timestamp, so re-running `05_figures.py` without new results leaves
`git status` clean. The PNGs were byte-identical before and after, so no figure content changed.

## Final summary

Setup: three pretrained models (Depth Anything V2 Large, Marigold v1.1 with an ensemble of 5, Depth Pro), inference only.
Data:
- Mirror3D on NYUv2 (125 images with mirrors).
- A 38-scene subset of the Booster training split (23 glass, 14 control, 1 mirror scene).
- 20 NYUv2 control images.

Alignment and statistics: predictions are aligned to GT by least-squares scale and shift outside the mirror and glass regions
(`fit_outside`). All CIs are 95% bootstrap CIs over images (1000 resamples, seed 0). Every number below appears in an earlier
checkpoint of this log, with its source file.

| | question | result | verdict |
|---|---|---|---|
| H1 | AbsRel inside mirror/glass ≥ 2 × rest, all models | mirrors: 4.12 / 2.42 / 4.67 (dav2 / marigold / depthpro); glass: 9.15 / 5.66 / 1.45 | **inconclusive** (mirrors: Marigold CI reaches 1.68; glass: Depth Pro 1.45 [0.97, 2.02]) |
| H2 | most mirror errors are "behind the surface" | behind share 0.98 / 0.70 / 0.99 | **inconclusive** (Marigold CI reaches 0.41) |
| H3 | error rises monotonically with darkening, and Marigold uncertainty with it | AbsRel at k = 0.03 above clean for every model and dataset; uncertainty rises at every step; 3 of 27 steps flat | **inconclusive** (no step significantly negative) |
| H4 | disagreement AUROC > 0.7 in low light, poor on mirrors | low light 0.746 / 0.827 / 0.758 (all CIs > 0.7); inside mirrors 0.767 / 0.664 / 0.794 (CIs include 0.7) | **inconclusive** (low-light part holds; mirror part not shown) |

Main findings for the report:
1. **Mirrors: the models see the reflection, but only sometimes.** When a model is wrong inside a mirror it is almost always
   too deep (Depth Anything, Depth Pro). But only 5–14% of mirror pixels are wrong by more than 25%; the failures concentrate in a
   few images with large mirrors (figure 1, row 1).
2. **Glass: Depth Pro differs from the other two.** Depth Anything and Marigold look through windows (Bedroom: about 7–8 m
   predicted against a 1.94 m pane). Depth Pro mostly predicts the pane (glass/rest ratio 1.45).
3. **Simulated low light hurts only modestly** (whole-image AbsRel +0.01 to +0.04 at 3% of the photons, with per-image
   re-alignment). Marigold's uncertainty tracks the darkening consistently.
4. **Disagreement between models is a useful GT-free error flag** (AUROC about 0.80–0.83 on clean images, 0.75–0.83 at k = 0.03).
   It is better than Marigold's own uncertainty, which is at chance inside mirrors (0.536). Disagreement does not become a better
   flag in the dark, and it is higher inside mirrors than elsewhere, so the "fail together" premise of H4 holds only partly.

Limitations to state in the report:
- Small samples for some cells: 23 Booster glass scenes; 13–29 images for in-mirror AUROC.
- Booster mirror category: only 1 scene.
- Booster labels: class 3 merges mirrors and clear glass; class 2 (tinted glass, TV screens) is excluded from GT.
- Darkening is a simplified sensor model: shot and read noise in linear light, no ISP, no gain.
- Mirror3D "virtual" depth is raw sensor depth: noisy, missing in 10/125 images.
- Depth Pro is both the reference for D and one of the evaluated models.
- The H1–H4 decision rules were operationalised by us before each result existed, and are recorded above and in
  `results/summary.md` / `results/disagreement.md`.

### Reproduce everything (from raw data on disk)
```
./.venv/bin/python scripts/00_check_env.py --device cuda
./.venv/bin/python scripts/01_prepare_data.py --dataset all
./.venv/bin/python scripts/02_run_models.py --device cuda --conditions clean dark_k0.3 dark_k0.1 dark_k0.03   # over 1 h on the RTX 4060 (dark levels alone: 59 min)
./.venv/bin/python scripts/03_evaluate.py --overwrite
./.venv/bin/python scripts/04_disagreement.py --overwrite --workers 6
./.venv/bin/python scripts/05_figures.py                                        # figures 1-5
./.venv/bin/python -m pytest -q tests
```
