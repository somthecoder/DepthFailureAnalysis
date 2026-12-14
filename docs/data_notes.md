# Data notes

Findings from inspecting the raw files. Numbers come from `scripts/inspect_raw.py` (output saved in
`results/data_inspection.txt`) or from `data/processed/*/index.csv` (written by `scripts/01_prepare_data.py`).

## Sources and downloads

| what | where | size on disk | how |
|---|---|---|---|
| Mirror3D NYU annotations | `https://aspis.cmpt.sfu.ca/projects/mirrors/mirror3d_zip_release/nyu.zip` | 8.5 MB | curl, unzipped to `data/raw/mirror3d/nyu/` |
| NYUv2 labeled set | `http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat` | 2.97 GB | curl to `data/raw/nyuv2/` |
| Booster labeled (stereo) archive, subset | `https://amsacta.unibo.it/id/eprint/6876/1/booster_gt.zip` (19.26 GB in total) | 2.2 GB extracted (1.74 GB compressed) | `scripts/download_booster_subset.py` (HTTP range requests, only the files we need) |

### Booster: the "monocular split" has no ground truth
- The record named in CLAUDE.md (AMS Acta 7161, "Booster Dataset - Monocular Split") contains only `booster_mono.zip`
  (1 GB): 21 **test** sequences, RGB + calibration, *"released without ground truth as it is used as test set"* (its README).
  There is no training split in that record.
- GT exists only in the stereo record (AMS Acta 6876), inside `booster_gt.zip` (19 GB, over our 10 GB limit).
  We therefore read the zip's central directory remotely and download only `train/balanced/<scene>/` →
  `camera_00/im0.png`, `disp_00.npy`, `mask_00.png`, `mask_cat.png`, `mask_cat_col.png`, `calib_00-02.xml`
  (plus `mask_cls*.png`, which exists only for the scene `Mirror`). The left camera of a calibrated stereo rig is
  a monocular image, so this is equivalent for our purposes.
- **38 training scenes, each with exactly one GT disparity map** (`disp_00.npy`). The extra `camera_00/imN.png`
  files are the same view under different lighting, which is out of scope. So there are at most **38 distinct GT
  samples**, below the 40 to 60 in CLAUDE.md.

## NYUv2 labeled `.mat` (HDF5 / v7.3)

| key | shape (as stored) | dtype | notes |
|---|---|---|---|
| `images` | (1449, 3, 640, 480) | uint8 | stored transposed: `img = images[i].transpose(2, 1, 0)` → 480×640×3 |
| `depths` | (1449, 640, 480) | float32 | meters, **hole-filled** (colorization). `.T` → 480×640 |
| `rawDepths` | (1449, 640, 480) | float32 | meters, projected to the RGB frame, **0 = invalid**, not filled |
| `labels` | (1449, 640, 480) | uint16 | 894 classes (`names`); `mirror` = 122 |

- `rawDepths` has an invalid border band that survives the crop (in the cropped frames, the first rows are invalid in every
  image). It is handled by `valid = rawDepths > 0` outside mirrors. The white RGB border (about 5 px in the full frame)
  is removed by Mirror3D's crop (visible in the sanity sheets).
- Intrinsics: NYUv2 toolbox `camera_params.m` (RGB camera): fx = 518.858, fy = 519.470, cx = 325.582, cy = 253.736
  (full frame). After the crop: cx − 16, cy − 12. Supporting check: the Mirror3D plane JSONs, evaluated with these
  intrinsics, agree with the refined depth to a median 0.8% (see below).

## Mirror3D (NYUv2 subset)

Contents of `nyu.zip` (all 456×608, flat `<folder>/<id>.png|json`, 125 ids from 43 to 1425):

| folder | content |
|---|---|
| `mirror_instance_mask_{precise,coarse}` | uint16 PNG, instance ids 0 (background), 1, 2, 3 |
| `delta_depth_{precise,coarse}` | uint16 PNG, mm, **values wrap around** (0 to 65535): negative deltas are stored mod 2^16 |
| `mirror_plane/<id>.json` | list of `{plane: [a,b,c,d], normal, mask_id}`, in camera coordinates in mm; 131 instances, at most 3 per image |

Facts found by reading Mirror3D's code (`mirror3d/utils/export_mat_image.py`, `mirror3d/dataset/gen_refinedD_from_delta.py`):
- The frames are the `.mat` frames **center-cropped to 608×456: rows 12:468, cols 16:624**.
- `refined_mm = uint16(depths * 1000) + delta` in uint16 arithmetic, so wraparound is intended. Their "raw_sensorD" is the
  **hole-filled** `depths`, not `rawDepths`.

Facts found by checking the data (`results/data_inspection.txt`):
- **Index mapping: Mirror3D id `i` = 0-based `.mat` index `i`**, even though their export script writes files named
  `i+1`. With index `i` the masks match NYU's own `mirror` label (median IoU 0.854); with `i−1` the IoU is 0.000.
  (Using `i−1` produced nonsense refined depth, which is how this was found.)
- With the right mapping, the refined depth is a plane inside every mirror: per instance, the fraction of mask pixels within 1% of a
  plane fit is min 0.95, median 1.00. 0 implausible values (< 0.3 m or > 15 m). It agrees with the annotated plane
  JSON to a median relative difference of 0.008.
- Outside mirrors, refined ≈ raw sensor where raw is valid (median |diff| per image ≤ 5.2 mm).
- Inside mirrors, raw sensor depth / refined surface depth: median 1.74 (p10 1.02, p90 2.39). The raw sensor sees the
  reflection, which is deeper. Raw coverage inside mirrors varies a lot: median 43% of mirror pixels, and 10 of 125 images
  have **no** valid raw pixels in the mirror (`index.csv`, `virtual_valid_frac_in_mirror`).

### What we store (`data/processed/mirror3d_nyu/<id>.npz`, 456×608, no resize)
- `depth` = refined precise depth in meters. `mask_mirror` = `hard_mask` = precise instance mask > 0. `mask_glass` is all False.
- `valid` = mirror pixels with refined > 0, **or** non-mirror pixels with `rawDepths > 0`. Hole-filled values are never
  used as GT; the mirror pixels are the annotated plane, not filled values.
- `depth_virtual` = `rawDepths` on mirror pixels where raw > 0, else 0.
- `category = mirror`. Intrinsics as above.

## NYUv2 controls (`data/processed/nyu_control/`)
- 20 frames, drawn by `np.random.default_rng(0).permutation(1449)` in order, skipping the Mirror3D ids and any frame whose
  `labels` contain a class whose name includes `mirror`, `window`, `glass` or `reflection`.
- `depth` = `rawDepths` (not filled), `valid = raw > 0`, all masks False, `category = control`.
- Caveat seen in the sanity sheets: label-based exclusion is imperfect. `nyu464` has a glass-topped table (labeled
  "table") and `nyu888` has steel fridges.

## Booster (`train/balanced`, left camera)

| file | format |
|---|---|
| `camera_00/im0.png` | RGB, 4112×3008, rectified (GT edges line up with the RGB in the sanity sheets) |
| `disp_00.npy` | float32 3008×4112, **disparity in pixels**, 0 = no GT (gt_valid 84% to 99%), no NaN |
| `calib_00-02.xml` | OpenCV FileStorage. Rectified `proj_matL` (fx = fy = f, cx, cy), `baselineLR` in **mm** (proj_matR Tx = −f·B confirms it). **f and B differ per scene** (f 4757 to 4848 px, B 81.8 to 82.9 mm) |
| `mask_00.png` | 255 / 0 = not occluded / occluded **in the right view**. 2% to 18% of pixels are occluded but still have GT; every no-GT pixel has mask 0. **Not used** for validity (irrelevant to a monocular model) |
| `mask_cat.png` | uint8 0..3 (see below). `mask_cat_col.png` is the same mask with a viridis palette |
| `mask_cls.png` | **scene `Mirror` only**: splits class 3 into 12 = the mirror, 14 = a clear bottle (checked visually; the crosstab with `mask_cat` is exact) |

- Depth: `depth_m = f * B_mm / disp / 1000`. Per-scene p1 to p99 range is 0.44 to 4.3 m (indoor tabletop distances; plausible).
- **`mask_cat` is a difficulty scale, not a material label** (Booster TPAMI'24, Sec. III-I: 4 classes with "higher classes
  correspond to higher levels of difficulty"). Visually confirmed on our scenes:
  - 0: opaque or diffuse
  - 1: glossy, rough metal, ceramic tiles (e.g. almost all of `Bathroom` 97% and `Shower` 99%, sinks, appliance bodies)
  - 2: tinted or textured glass and similar (e.g. microwave and oven door glass, TV screens (`TV` 81%), the bottle in `Bottle1`)
  - 3: "mirrors and transparent glass" (clear bottles, jars, windows, the mirror)
- **Mapping (decided 2026-12-13, `configs/default.yaml: booster_masks`):**
  - `mask_mirror = (mask_cls == 12)` (scene `Mirror` only)
  - `mask_glass = (mask_cat == 3) & ~mirror`
  - **class 2 is removed from GT** (`valid = False`), so semi-transparent surfaces (tinted glass, TV screens, the bottle in
    `Bottle1`) end up in neither the glass region nor `rest`
  - class 1 (glossy, opaque) stays in `rest`.

  Why: with class 2 in `rest`, real glass would sit in the comparison region and bias H1 towards "not supported".
  Counting class 2 as glass would mix TV screens and tinted doors into "glass". Cost: fewer valid pixels in a few
  scenes (`TV` keeps 18% of its pixels, `TV2` 53%, `Oven2` 62%; `index.csv`).
  Result: 23 glass, 1 mirror and 14 scenes with no class-3 pixels (`category = control`): Bottle1, Case, DogHouse, Door,
  ExtractorFan, OilCan, Oven2, Pots1, Shower, Sink, TV, TV1, TV2, Tablet.
- Selection rule: every train/balanced scene with GT (38, decided 2026-12-13 to use all of them), one image (`im0`) per scene. `subsample.booster_n = 50` is
  not reached, so no random draw happens (seed 0 would be used if it were).
- Processed at 1024×749 (long side 1024): RGB with area interpolation, depth and masks with nearest neighbour,
  intrinsics scaled with the pixel-centre convention.

## Model output spaces (verified empirically, Phase 2)

`python scripts/02b_verify_spaces.py` → `results/output_space_check.csv`. Per image, Pearson r of the raw clean
prediction with GT and with 1/GT, over valid pixels outside the 5 px-dilated hard mask. 183 images per model.

| model | declared space | better correlate (share of images) | median r(pred, GT) / r(pred, 1/GT) by dataset (booster, mirror3d_nyu, nyu_control) | verdict |
|---|---|---|---|---|
| dav2 | disparity | 1/GT (100%) | −0.958 / 0.988, −0.943 / 0.988, −0.941 / 0.988 | matches the table |
| marigold | affine_depth | GT (100%) | 0.983 / −0.965, 0.978 / −0.945, 0.981 / −0.948 | matches the table |
| depthpro | metric_depth | GT (100%) | 0.992 / −0.972, 0.985 / −0.947, 0.987 / −0.950 | matches the table |

Depth Pro's absolute scale: median over images of median(pred/GT) is 1.149 on Booster, 0.994 on Mirror3D and 1.024 on the
NYU controls. So it is close to metric on NYU, but about 15% too far on Booster's close-range 12 MP scenes (downsampled).

## Synthetic low light (Phase 4)

- `src/depthfail/darken.py` implements the CLAUDE.md formula exactly: sRGB → linear, expected electrons
  `k * x * 1000`, Poisson shot noise + N(0, 2 e-) read noise, clip, no gain, back to sRGB uint8. **This is a simplified sensor
  model.** It applies noise per sRGB channel on already-processed images: no Bayer mosaic, demosaicing, white balance,
  tone curve or denoiser.
- Levels: `clean` (k = 1.0, no noise; the original image), `dark_k0.3`, `dark_k0.1`, `dark_k0.03`, applied to all 183
  processed images (not a subset). GT is unchanged.
- Seed per image and level: `zlib.crc32(f"{seed}/{dataset}/{sample_id}/{condition}")`, with `darken.seed = 0`. It is
  stable across runs and identical for all three models (`scripts/02_run_models.py`, `condition_rgb`).
- Example strip: `figures/fig4_examples.png` (Mirror3D sample 46 at every level).
