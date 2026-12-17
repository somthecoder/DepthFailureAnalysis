# Do Depth Models See the Mirror or the Reflection?

Failure analysis of three pretrained monocular depth estimators (Depth Anything V2 Large, Marigold v1.1,
Depth Pro) on mirrors (Mirror3D/NYUv2), glass (Booster) and synthetic low light. Inference only.

- Report: `report/main.tex` (build with `cd report && latexmk -pdf main.tex`; figures come from `figures/`).
- Results: `results/summary.md`, `results/disagreement.md`, `results/hypothesis_H*.csv`.
- Full log with every number and its source: `docs/results_log.md`. Data formats: `docs/data_notes.md`.

## Layout

```
configs/default.yaml     all paths, model settings, darkening levels, thresholds
src/depthfail/           data loaders, model wrappers, darkening, alignment, metrics, disagreement
scripts/00-05_*.py       pipeline stages (each takes --limit, --device and resumes)
tests/                   CPU unit tests on synthetic data
results/  figures/       outputs (committed)
data/  cache/            raw/processed data and cached predictions (not committed)
```

## Setup

Python 3.11 and a CUDA GPU (tested on an RTX 4060, 8 GB).

```
python -m venv .venv
./.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
./.venv/bin/pip install -e .
```

## Data (about 5 GB, not included)

| dataset | source | put in |
|---|---|---|
| Mirror3D NYU annotations (8.5 MB) | https://aspis.cmpt.sfu.ca/projects/mirrors/mirror3d_zip_release/nyu.zip | unzip to `data/raw/mirror3d/nyu/` |
| NYUv2 labeled set (2.97 GB) | http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat | `data/raw/nyuv2/` |
| Booster training split, subset (2.2 GB) | `python scripts/download_booster_subset.py --out data/raw/booster` | `data/raw/booster/` |

## Reproduce

```
./.venv/bin/python scripts/00_check_env.py --device cuda
./.venv/bin/python scripts/01_prepare_data.py --dataset all
./.venv/bin/python scripts/02_run_models.py --device cuda --conditions clean dark_k0.3 dark_k0.1 dark_k0.03   # over 1 h on an RTX 4060
./.venv/bin/python scripts/03_evaluate.py --overwrite
./.venv/bin/python scripts/04_disagreement.py --overwrite --workers 6
./.venv/bin/python scripts/05_figures.py
./.venv/bin/python -m pytest -q tests
```

Add `--limit 5` to any script for a quick smoke test.
