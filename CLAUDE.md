# Project: Do Depth Models See the Mirror or the Reflection?

Failure analysis of pretrained monocular depth estimators on mirrors, glass and low light.

## Context (read first)

- Computer vision course project, 2 students, **only a few days total**. Simple, correct and finished beats clever.
- **Inference only. No training or fine-tuning of any kind.**
- Three pretrained models from different families: Depth Anything V2 (discriminative ViT), Marigold (diffusion), Depth Pro (metric ViT).
- Primary machine: Linux box with one **RTX 4060 (8 GB VRAM)**. Google Colab (T4) is the fallback for the partner without a GPU.

## Scope and time budget

We have about 3 working days. Plan to that budget: when time is tight, cut, don't extend.

| day | phases | must exist by end of day |
|---|---|---|
| 1 | 0, 1, start of 2 | all 3 models run on the GPU; processed data and sanity sheets |
| 2 | 2, 3, 4 | cached predictions; `results/summary.md` (minimum goal); low-light results |
| 3 | 5, 6 | disagreement results; all figures; final `docs/results_log.md` |

**Out of scope. Do not build or suggest these:** Blender or any synthetic rendering, the students' own photos, water and thin-structure categories, mitigation experiments (in-painting, low-light enhancement), fine-tuning, extra models, hyperparameter sweeps.

**Time boxes:** if one blocker (a download, a data format, a model that won't load) takes more than 1 to 2 hours, stop and propose the fallback instead of pushing on.
- Mirror3D / NYUv2 frames unavailable → use Booster's specular masks for the mirror category, drop the reflection rate, keep the behind-surface rate.
- Marigold too slow → `ensemble_size: 3`.
- Darkening behind schedule → darken a fixed random subset of 40 images.

## Research questions

- **RQ1 (where):** How much worse is each model inside mirror and glass regions than in the rest of the image and in normal scenes?
- **RQ2 (how):** Inside mirrors and glass, does each model predict the *surface*, or the scene *behind* it (the reflection, or the background seen through the glass)?
- **RQ3 (low light):** How does error grow as images are synthetically darkened?
- **RQ4 (flagging):** Does cross-model disagreement, computed without ground truth, and Marigold's ensemble uncertainty predict where the models are wrong?

## Hypotheses (pre-registered: the students may edit these BEFORE any results exist; never change them after)

- H1: For all three models, AbsRel inside mirror and glass regions is at least 2x AbsRel in the rest of the image.
- H2: Most mirror-pixel errors are "behind-surface" errors (prediction deeper than the surface), i.e. the models see the reflection.
- H3: Error rises monotonically with darkening, and Marigold's uncertainty rises with it.
- H4: Disagreement predicts bad pixels well under low light (AUROC > 0.7) but poorly on mirrors, because the models fail together there.

Report each hypothesis as supported, not supported, or inconclusive, with the numbers. Negative results are fine.

## Hard rules

1. **Never invent numbers.** Every number in results, logs or summaries must come from a script that actually ran. If something fails, say so plainly.
2. **Never guess data formats.** Before writing a loader, inspect the files: keys, shapes, dtypes, min/max, units, mask label values. Write the findings to `docs/data_notes.md`.
3. **Write our own evaluation code** (alignment, metrics, analysis). Do not import third-party depth-benchmark toolkits. Using `transformers`/`diffusers` for inference and numpy/scipy/scikit-learn for generic math and stats is fine.
4. **Ask before:** downloading more than 10 GB, changing a hypothesis, changing a metric definition, or deleting data.
5. **Keep it simple:** argparse + one YAML config. No Hydra, W&B, Lightning or other frameworks.
6. Every script takes `--limit N` (for smoke tests) and `--device`, and can resume (skip outputs that already exist).
7. Fixed seeds everywhere (numpy, torch, diffusion generator, darkening noise, bootstrap).
8. GPU memory: load one model at a time, use fp16 where supported, run all images and conditions for that model, then `del` the model and call `torch.cuda.empty_cache()` before loading the next.

## Environment

- Python 3.11 in a venv (or uv). CUDA build of torch.
- Packages: torch, torchvision, transformers (a recent version that includes DepthPro), diffusers, accelerate, numpy, scipy, opencv-python, pillow, h5py (NYUv2 `.mat` files are HDF5 / v7.3), pandas, matplotlib, scikit-learn, pyyaml, tqdm, pytest.
- Pin exact versions in `requirements.txt` once everything works.

## Repo layout

```
CLAUDE.md
requirements.txt
configs/default.yaml          # paths, resolution, model settings, darkening levels, thresholds
src/depthfail/
  data/common.py              # Sample dataclass + load/save of processed .npz
  data/booster.py
  data/mirror3d_nyu.py
  models/base.py              # common predict() interface
  models/dav2.py
  models/marigold.py
  models/depthpro.py
  darken.py
  align.py
  metrics.py
  disagreement.py
  viz.py
scripts/
  00_check_env.py
  01_prepare_data.py          # raw -> data/processed/<dataset>/<sample_id>.npz + index.csv
  02_run_models.py            # cached predictions
  03_evaluate.py              # results/metrics.csv + summaries
  04_disagreement.py
  05_figures.py
notebooks/colab_run.ipynb     # optional: clone repo, install, run scripts on Colab
tests/                        # synthetic-data tests, CPU only
docs/data_notes.md
docs/results_log.md
data/raw/  data/processed/  cache/  results/  figures/
```

`.gitignore`: `data/`, `cache/`, model weights. Commit `results/*.csv`, summaries and figures.

## Data

### Processed sample format (one `.npz` per image)

| key | type | meaning |
|---|---|---|
| `rgb` | uint8 HxWx3 | image |
| `depth` | float32 HxW, meters | **surface** ground truth; 0 = invalid |
| `valid` | bool HxW | GT valid |
| `hard_mask` | bool HxW | union of hard-material pixels |
| `mask_mirror`, `mask_glass` | bool HxW | per-class masks (all False if not present) |
| `depth_virtual` | float32 HxW, meters (optional) | approximate depth *behind* the surface (reflection), 0 where unknown |
| `fx, fy, cx, cy` | float (optional) | intrinsics at processed resolution |
| `category` | str | `mirror`, `glass`, or `control` (dominant hard class) |
| `source_id` | str | original file id |

Resize once, in `01_prepare_data.py`: long side at most `processing.max_side` (default 1024). RGB with area interpolation; depth and masks with nearest neighbour. Scale intrinsics to match.

### Booster: glass and transparent surfaces, plus specular ones

- Source: "Booster Dataset - Monocular Split", University of Bologna AMS Acta, DOI 10.6092/unibo/amsacta/7161 (project site: Booster benchmark, CVLAB Bologna).
- **Only the training split has ground truth.** The test splits contain only RGB and calibration. Use the training split.
- The GT may be stored as depth or as disparity. Check. If it's disparity, convert with depth = fx * baseline / disparity using the calibration file. Confirm units (mm vs m) and check that depths look like plausible indoor values (roughly 0.3 to 10 m).
- Material segmentation masks: inspect the label values, look up their meaning in the dataset README or paper, record it in `docs/data_notes.md`, and map them to `mask_glass` (transparent) and `mask_mirror` (specular or mirror).
- Images are 12 MP. Downsample.
- Subsample about 40 to 60 images spread across scenes; don't take many from one scene. Record the selection rule and seed.
- Some mono samples include extra photos of the same scene under different lighting. Ignore them; they're out of scope.

### Mirror3D on NYUv2: mirrors

- Annotations: `nyu.zip` (about 8.5 MB) from the Mirror3D project page: `https://aspis.cmpt.sfu.ca/projects/mirrors/mirror3d_zip_release/nyu.zip`. Code and data-prep docs: GitHub `3dlg-hcvc/mirror3d`, file `docs/Mirror3D_dataset.md`.
- The NYUv2 subset is 125 RGB-D images with 131 annotated mirror planes. The zip holds annotations only: **RGB and raw depth come from NYUv2 itself.**
- **First task:** read `docs/Mirror3D_dataset.md` and work out exactly which NYUv2 files are needed (the labeled `.mat`, or raw per-scene dumps) and how large they are. If raw scene dumps are needed, download only the scenes used. If it would be over 10 GB, or the download is blocked, STOP and report. The fallback is to use Booster's mirror and specular masks for the mirror category.
- Two depths per image:
  - **Refined depth** (mirror plane filled in) = surface ground truth, stored as `depth`.
  - **Raw sensor depth** inside the mirror roughly equals the reflected (virtual) depth, but it's noisy and has holes. Store it as `depth_virtual` for mirror pixels only, where valid.
- NYUv2 pitfalls: the labeled `.mat` has `depths` (hole-filled) and `rawDepths`. Never use hole-filled depth inside mirrors. Handle the invalid white border around NYUv2 frames. Check the depth PNG scale factor; don't assume it.

### Control

- The non-hard pixels of every image (region `rest`, see Metrics).
- Optional, and only if the NYUv2 data is already downloaded for Mirror3D: about 20 NYUv2 images with no mirrors, as whole-image controls. Otherwise skip.

### Low light: synthetic darkening (`darken.py`)

Applied at inference time to the processed RGB. GT is unchanged.

```
darken(rgb_uint8, k, seed, full_well=1000, read_noise=2.0, gain=False):
  x = srgb_to_linear(rgb / 255)
  e = k * x * full_well                       # expected photo-electrons
  e = poisson(e) + normal(0, read_noise)      # shot noise + read noise
  y = clip(e / full_well, 0, 1)
  if gain: y = clip(y / k, 0, 1)              # optional "high ISO" variant
  return round(linear_to_srgb(y) * 255) as uint8
```

- Levels `k in {1.0, 0.3, 0.1, 0.03}` (`k = 1.0` with no noise is the clean baseline). Default `gain=False`.
- Darken all processed images, or a fixed random subset of 40 if time is short.
- Save a few darkened examples for figures. The report must say this is a simplified sensor model.

## Models (`models/`)

Common interface:

```python
predict(rgb: np.ndarray[uint8, HxWx3]) -> dict(
    pred=np.ndarray[float32, HxW],   # at input resolution
    space="disparity" | "affine_depth" | "metric_depth",
    extras={...},
)
```

| model | Hugging Face id | library | output space | notes |
|---|---|---|---|---|
| Depth Anything V2 Large | `depth-anything/Depth-Anything-V2-Large-hf` | transformers `AutoModelForDepthEstimation` | `disparity` (relative inverse depth; bigger = closer) | upsample to input size |
| Marigold v1.1 | `prs-eth/marigold-depth-v1-1` | diffusers `MarigoldDepthPipeline` | `affine_depth` (bigger = farther) | fp16; `ensemble_size` from config (default 5); default steps from checkpoint; `output_uncertainty=True`; fixed `generator`; save uncertainty in `extras` |
| Depth Pro | `apple/DepthPro-hf` | transformers `DepthProForDepthEstimation` + `DepthProImageProcessor` | `metric_depth` (meters) | use `post_process_depth_estimation(..., target_sizes=[(H, W)])`; save `focal_length` and `field_of_view` in `extras` |

- **Verify each model's output space empirically** on a few control images. Correlate the raw prediction with GT depth and with 1/GT: disparity-space outputs should correlate positively with 1/GT, depth-space outputs with GT. Record the result in `docs/data_notes.md`. If a model contradicts the table, trust the evidence and flag it.
- Cache: `cache/preds/<model>/<dataset>/<sample_id>__<condition>.npz` holding `pred` and the extras. Skip files that already exist. Write `cache/preds/<model>/meta.json` with the model id, library versions, dtype and settings.
- Conditions: `clean`, `dark_k0.3`, `dark_k0.1`, `dark_k0.03`.

## Alignment (`align.py`)

- Least-squares scale and shift: minimize the sum over fit pixels of (s*p + t - g)^2, solved in closed form (`np.linalg.lstsq` on [p, 1]).
- **Align in each model's native space:**
  - `disparity`: fit to GT disparity (1/depth), then depth = 1 / max(aligned, 1/max_depth).
  - `affine_depth`: fit to GT depth directly.
  - `metric_depth`: evaluate **both** raw (`align=none`) and scale-and-shift aligned in depth.
- **Fit region (default variant `fit_outside`):** `valid & ~dilate(hard_mask, r)`, with r = 5 px. The hard regions are excluded so the fit can't absorb the failure we're measuring. Also compute variant `fit_whole` (all valid pixels) for comparison. Record the variant in every result row.
- If there are fewer than 1000 fit pixels, skip the sample and log it.
- Clamp final depth to `[min_depth, max_depth]` from config (defaults 0.1 m and 20 m).
- **Tests (pytest, CPU, synthetic data):**
  1. pred = a*gt + b → recovers a, b, and depth exactly
  2. pred = a/gt + b (disparity) → recovers depth exactly
  3. large outliers planted inside `hard_mask` don't change the `fit_outside` result
  4. disparity ↔ depth round trip
  5. metrics on a perfect prediction give AbsRel = 0, RMSE = 0, δ1 = 1

## Metrics (`metrics.py`)

Computed per image × model × condition × alignment variant × region.

**Regions** (all intersected with `valid`), using 3 px erosion and dilation:
- `hard_interior` = erode(hard_mask). Also per class: `mirror_interior`, `glass_interior`.
- `boundary` = dilate(hard_mask) & ~erode(hard_mask)
- `rest` = ~dilate(hard_mask)
- `whole` = all valid pixels

**Metrics:**
- AbsRel = mean(|p - g| / g)
- RMSE = sqrt(mean((p - g)^2)), in meters
- δ1 = mean(max(p/g, g/p) < 1.25)
- **Behind-surface rate** (key metric for RQ2), in hard regions: fraction of pixels with p > 1.25*g. **In-front rate:** fraction with p < g/1.25. Rationale: a mirror's reflection and the background behind glass are always farther than the surface, so "deeper than the surface" is the signature of seeing through or into it.
- **Reflection rate** (Mirror3D only): over mirror pixels where `depth_virtual` is valid and |virtual - surface| / surface > 0.25 (so the two can be told apart), the fraction where |log p - log virtual| < |log p - log surface|.
- If a region has fewer than 200 pixels, the value is NaN.

**Aggregation:**
- Average per image first, then across images, per (dataset, category, model, condition, variant, region).
- 95% CIs by bootstrapping over **images** (1000 resamples, fixed seed). Never treat pixels as independent samples.

**Outputs:**
- `results/metrics.csv` in long format: `dataset, sample_id, category, condition, model, align_variant, region, metric, value`
- `results/summary.csv` and `results/summary.md` (readable tables with CIs)

## Disagreement (`disagreement.py`): must not use ground truth

- Reference = Depth Pro's metric prediction for the same image and condition.
- Align Depth Anything V2 (in disparity space, against 1/reference) and Marigold (in depth space, against the reference) to that reference using **all pixels**: no GT, no GT masks.
- Disagreement map D = per-pixel standard deviation of log depth across the three reference-aligned predictions.
- Also use Marigold's ensemble uncertainty map U.
- Target: for each model's GT-aligned prediction (default variant), a pixel is bad if max(p/g, g/p) > 1.25 (valid pixels only).
- Evaluate per category and condition:
  - AUROC of D for detecting each model's bad pixels; AUROC of U for Marigold's bad pixels
  - Sparsification curves: drop the top x% of pixels by D (x = 0 to 90%) and plot the AbsRel of what remains, against the oracle (sorted by true error) and a random ordering; report AUSE
- Output: `results/disagreement.csv`.

## Figures (`05_figures.py`, matplotlib, PNG + PDF in `figures/`)

1. Qualitative grid for about 6 mirror and glass images: RGB | GT | each model (aligned) | error maps. **Pick images by a stated rule** (e.g. 2 with the highest, 2 near the median and 2 with the lowest behind-surface rate), not by hand.
2. AbsRel and δ1 by region × model × category, with CIs.
3. Behind-surface rate and reflection rate by model.
4. Low light: metric vs darkening level per model, plus Marigold uncertainty vs level.
5. ROC and sparsification curves for disagreement.
6. Sanity sheets (Phase 1): masks overlaid on RGB, GT depth colormaps.

## Phases: STOP and report at each checkpoint

| phase | work | checkpoint |
|---|---|---|
| 0 | venv, `00_check_env.py`: torch, CUDA, VRAM, library versions; load each model and run it on one 512x384 dummy image; print runtime and peak memory | all 3 models run on the GPU |
| 1 | downloads, inspection, `docs/data_notes.md`, loaders, `01_prepare_data.py`, sanity sheets | **humans look at the sanity sheets before anything else** |
| 2 | `02_run_models.py --limit 5`, verify output spaces; then full clean run | predictions cached, spaces verified |
| 3 | `align.py`, `metrics.py`, tests pass, `03_evaluate.py`, figures 2 and 3 | **minimum goal results exist** |
| 4 | darkening conditions, inference, evaluation, figure 4 | low-light results |
| 5 | `04_disagreement.py`, figure 5 | flagging results |
| 6 | figure 1, final `results_log.md` | report-ready |

If time runs short, priority is 0 → 1 → 2 → 3 → figure 1 → 4 → 5.

At each checkpoint:
- Summarize what was done, what was verified and what is still open.
- Give the exact commands to reproduce it.
- Append that summary to `docs/results_log.md`. Every number there must cite the command or file that produced it.
- Suggest a commit message.

## Team split

- Partner A owns `src/depthfail/data/`, `darken.py` and `01_prepare_data.py`.
- Partner B owns `models/`, `align.py`, `metrics.py`, `disagreement.py` and scripts 02 to 05.
- The `Sample` format in `data/common.py` and the `predict()` interface are the contract between the two. Don't change either without flagging it.

## Default config (`configs/default.yaml`)

```yaml
paths: {raw: data/raw, processed: data/processed, cache: cache/preds, results: results, figures: figures}
processing: {max_side: 1024}
depth_range: {min: 0.1, max: 20.0}
models:
  dav2: {id: depth-anything/Depth-Anything-V2-Large-hf, dtype: fp16}
  marigold: {id: prs-eth/marigold-depth-v1-1, dtype: fp16, ensemble_size: 5, seed: 0}
  depthpro: {id: apple/DepthPro-hf, dtype: fp16}
darken: {levels: [1.0, 0.3, 0.1, 0.03], full_well: 1000, read_noise: 2.0, gain: false, seed: 0}
align: {exclude_dilate_px: 5, min_fit_pixels: 1000}
regions: {erode_px: 3, dilate_px: 3, min_region_pixels: 200}
thresholds: {delta: 1.25, behind_factor: 1.25, virtual_separation: 0.25}
bootstrap: {n: 1000, seed: 0}
subsample: {booster_n: 50, seed: 0}
```
