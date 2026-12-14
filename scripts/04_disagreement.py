"""Phase 5: can cross-model disagreement (no GT) and Marigold's uncertainty flag where the models are wrong?

Per image and condition:
  D  = std of log depth across Depth Pro (reference) and DAv2 / Marigold aligned to it on all pixels (no GT, no masks)
  U  = Marigold ensemble uncertainty (from the prediction cache)
  bad pixels of model m = max(p/g, g/p) > delta for m's GT-aligned prediction (fit_outside), valid pixels only
  AUROC of D (each model) and of U (Marigold) per region; ROC curve and sparsification curves on the whole image.

Outputs (results/):
  disagreement.csv          per image: dataset, sample_id, category, condition, model, signal, region, metric, value
  disagreement_summary.csv  mean + 95% bootstrap CI over images, per (dataset, category, condition, model, signal, region, metric);
                            category/dataset "all" = pooled
  disagreement_curves.csv   mean ROC (TPR at fixed FPR) and sparsification curves over images
  hypothesis_H4.csv, disagreement.md   H4 verdict with the rule from docs/results_log.md
Per-image intermediate results are cached in cache/disagreement/ (resume: existing files are skipped).

Usage: python scripts/04_disagreement.py [--datasets ...] [--conditions ...] [--limit N] [--workers N] [--overwrite]
"""
import argparse
import json
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
from tqdm import tqdm

from depthfail.align import fit_mask, to_depth
from depthfail.config import REPO, load_config
from depthfail.data.common import load_sample
from depthfail.disagreement import auroc, ause, disagreement_map, roc_at, sparsification
from depthfail.metrics import bootstrap_mean_ci, regions

MODELS = ["dav2", "marigold", "depthpro"]
REF = "depthpro"
CONDITIONS = ["clean", "dark_k0.3", "dark_k0.1", "dark_k0.03"]
AUROC_REGIONS = ["whole", "rest", "hard_interior", "mirror_interior", "glass_interior"]
VARIANT = "fit_outside"


def process(job):
    """One (dataset, sample) for all conditions. Writes one JSON per condition. Returns list of error strings."""
    cfg, ds, sid, conditions, overwrite = job
    proc, cache = REPO / cfg["paths"]["processed"], REPO / cfg["paths"]["cache"]
    outdir = REPO / "cache" / "disagreement" / ds
    outdir.mkdir(parents=True, exist_ok=True)
    dr, dc, th = cfg["depth_range"], cfg["disagreement"], cfg["thresholds"]
    fractions = np.round(np.arange(0, dc["spars_max"] + 1e-9, dc["spars_step"]), 6)
    grid = np.linspace(0, 1, dc["roc_grid_points"])
    errors, s, regs = [], None, None
    for cond in conditions:
        out = outdir / f"{sid}__{cond}.json"
        if out.exists() and not overwrite:
            continue
        files = {m: cache / m / ds / f"{sid}__{cond}.npz" for m in MODELS}
        if not all(f.exists() for f in files.values()):
            errors.append(f"{ds}/{sid}/{cond}: missing predictions")
            continue
        if s is None:
            s = load_sample(proc / ds / f"{sid}.npz")
            regs = regions(s, cfg["regions"]["erode_px"], cfg["regions"]["dilate_px"])
        preds, unc = {}, None
        for m, f in files.items():
            with np.load(f) as z:
                preds[m] = (z["pred"], str(z["space"]))
                if m == "marigold":
                    unc = z["extras_uncertainty"]
        D = disagreement_map(preds, REF, dr["min"], dr["max"])  # no GT used here
        fit = fit_mask(s.valid, s.hard_mask, VARIANT, cfg["align"]["exclude_dilate_px"])
        if fit.sum() < cfg["align"]["min_fit_pixels"]:
            errors.append(f"{ds}/{sid}/{cond}: too few fit pixels")
            continue
        rows, curves = [], {}
        seed = zlib.crc32(f"{dc['seed']}/{ds}/{sid}/{cond}".encode())
        for m in MODELS:
            p, _ = to_depth(preds[m][0], preds[m][1], s.depth, fit, VARIANT, dr["min"], dr["max"])
            g = s.depth
            signals = {"D": D} | ({"U": unc} if m == "marigold" else {})
            for rn in AUROC_REGIONS:
                rm = regs[rn]
                n = int(rm.sum())
                ratio = p[rm] / g[rm]
                bad = np.maximum(ratio, 1 / ratio) > th["delta"]
                nb = int(bad.sum())
                ok = nb >= dc["min_class_pixels"] and n - nb >= dc["min_class_pixels"]
                for sig, smap in signals.items():
                    base = dict(model=m, signal=sig, region=rn)
                    rows.append(base | dict(metric="auroc", value=auroc(smap[rm], bad) if ok else np.nan))
                    rows.append(base | dict(metric="bad_rate", value=nb / n if n else np.nan))
                    rows.append(base | dict(metric="n_pixels", value=n))
                    rows.append(base | dict(metric="mean_signal", value=float(smap[rm].mean()) if n else np.nan))
                    if rn == "whole":
                        if ok:
                            curves[f"roc/{m}/{sig}"] = roc_at(smap[rm].astype(np.float64), bad, grid).tolist()
                        err = np.abs(p[rm] - g[rm]) / g[rm]
                        oracle = sparsification(err, None, fractions)
                        curve = sparsification(err, smap[rm], fractions)
                        rand = sparsification(err, None, fractions, rng=np.random.default_rng(seed))
                        curves[f"spars/{m}/{sig}"] = curve.tolist()
                        curves[f"spars/{m}/oracle"] = oracle.tolist()
                        curves[f"spars/{m}/random"] = rand.tolist()
                        rows.append(base | dict(metric="ause", value=ause(curve, oracle, fractions)))
                        rows.append(base | dict(metric="ause_random", value=ause(rand, oracle, fractions)))
        out_tmp = out.with_suffix(".tmp")
        out_tmp.write_text(json.dumps(dict(dataset=ds, sample_id=sid, category=s.category, condition=cond, rows=rows,
                                           curves=curves, fractions=fractions.tolist(), fpr_grid=grid.tolist())))
        out_tmp.replace(out)
    return errors


def load_all(datasets, conditions, ids_by_ds):
    rows, curves = [], []
    for ds in datasets:
        for sid in ids_by_ds[ds]:
            for c in conditions:
                f = REPO / "cache" / "disagreement" / ds / f"{sid}__{c}.json"
                if not f.exists():
                    continue
                j = json.loads(f.read_text())
                base = dict(dataset=ds, sample_id=sid, category=j["category"], condition=c)
                rows += [base | r for r in j["rows"]]
                for k, v in j["curves"].items():
                    kind, m, sig = k.split("/")
                    x = j["fpr_grid"] if kind == "roc" else j["fractions"]
                    curves += [base | dict(curve=kind, model=m, signal=sig, x=xi, y=yi) for xi, yi in zip(x, v)]
    return pd.DataFrame(rows), pd.DataFrame(curves)


def pooled(df):
    """Add pooled groups: category 'all' per dataset, and dataset 'all' / category 'all'."""
    return pd.concat([df, df.assign(category="all"), df.assign(dataset="all", category="all")], ignore_index=True)


def summarize(df, cfg):
    b = cfg["bootstrap"]
    d = pooled(df[df.metric.isin(["auroc", "ause", "ause_random", "bad_rate", "mean_signal"])])
    keys = ["dataset", "category", "condition", "model", "signal", "region", "metric"]
    out = []
    for key, g in d.groupby(keys, sort=True):
        mean, lo, hi, n = bootstrap_mean_ci(g.value.values, b["n"], b["seed"])
        out.append(dict(zip(keys, key)) | dict(mean=mean, ci_lo=lo, ci_hi=hi, n_images=n))
    return pd.DataFrame(out)


def mean_curves(cv):
    d = pooled(cv)
    return d.groupby(["dataset", "category", "condition", "curve", "model", "signal", "x"], sort=True).y.agg(
        ["mean", "count"]).reset_index().rename(columns={"mean": "y", "count": "n_images"})


def h4(summary):
    def pick(ds, cat, cond, region):
        t = summary[(summary.dataset == ds) & (summary.category == cat) & (summary.condition == cond) & (summary.signal == "D")
                    & (summary.region == region) & (summary.metric == "auroc")].set_index("model").reindex(MODELS)
        return t.assign(test=f"{ds}/{cat}/{cond}/{region}")
    low, mir = pick("all", "all", "dark_k0.03", "whole"), pick("mirror3d_nyu", "all", "clean", "mirror_interior")
    if low[["ci_lo", "ci_hi"]].isna().any().any() or mir[["ci_lo", "ci_hi"]].isna().any().any():
        v = "inconclusive (AUROC undefined for some model)"
    elif (low.ci_lo > 0.7).all() and (mir.ci_hi < 0.7).all():
        v = "supported"
    elif (low.ci_hi < 0.7).any() or (mir.ci_lo > 0.7).any():
        v = "not supported"
    else:
        v = "inconclusive"
    t = pd.concat([low.assign(part="low light"), mir.assign(part="mirrors")]).reset_index()
    return t[["part", "test", "model", "mean", "ci_lo", "ci_hi", "n_images"]], v


def fmt(m, lo, hi, nd=3):
    return "n/a" if not np.isfinite(m) else f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def write_md(summary, h4t, h4v, path):
    L = ["# Disagreement and uncertainty as error flags (auto-generated by scripts/04_disagreement.py)", "",
         "D = per-pixel std of log depth across Depth Pro and DAv2 / Marigold aligned to Depth Pro on all pixels (no GT). "
         "U = Marigold ensemble uncertainty. A pixel is bad for model m if max(p/g, g/p) > 1.25 for m's GT-aligned "
         "(`fit_outside`) prediction. AUROC per image, then mean over images with 95% bootstrap CI over images; images with "
         "fewer than 20 bad or 20 good pixels in a region are left out of that region (n = images used). 0.5 = chance.", "",
         "## H4", "",
         "Rule (docs/results_log.md, written before any result): supported if for all three models the low-light AUROC "
         "(all images, dark_k0.03, whole image) has CI lower bound > 0.7 AND the mirror AUROC (Mirror3D, clean, inside mirrors) "
         "has CI upper bound < 0.7; not supported if any low-light CI upper bound < 0.7 or any mirror CI lower bound > 0.7; "
         "otherwise inconclusive.", "", "| part | test | model | AUROC of D [95% CI] | n images |", "|---|---|---|---|---|"]
    for _, r in h4t.iterrows():
        L.append(f"| {r.part} | {r.test} | {r.model} | {fmt(r['mean'], r.ci_lo, r.ci_hi)} | {r.n_images:.0f} |")
    L += ["", f"**H4: {h4v}**", ""]
    cats = [("all", "all"), ("mirror3d_nyu", "mirror"), ("booster", "glass"), ("booster", "control"), ("nyu_control", "control")]
    for region in ("whole", "hard_interior", "rest"):
        L += [f"## AUROC, region `{region}`", "", "| dataset | category | model | signal | " + " | ".join(CONDITIONS) + " |",
              "|---|---|---|---|" + "---|" * len(CONDITIONS)]
        for ds, cat in cats:
            for m in MODELS:
                for sig in (["D", "U"] if m == "marigold" else ["D"]):
                    t = summary[(summary.dataset == ds) & (summary.category == cat) & (summary.model == m) & (summary.signal == sig)
                                & (summary.region == region) & (summary.metric == "auroc")].set_index("condition")
                    if t.empty or t["mean"].isna().all():
                        continue
                    cells = [fmt(*t.loc[c, ["mean", "ci_lo", "ci_hi"]]) + f" (n={t.loc[c, 'n_images']})" if c in t.index else "n/a"
                             for c in CONDITIONS]
                    L.append(f"| {ds} | {cat} | {m} | {sig} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Inside mirrors and glass (clean)", "", "| dataset | region | model | signal | AUROC | bad-pixel rate | n images (AUROC) |",
          "|---|---|---|---|---|---|---|"]
    for ds, rn in (("mirror3d_nyu", "mirror_interior"), ("booster", "glass_interior")):
        for m in MODELS:
            for sig in (["D", "U"] if m == "marigold" else ["D"]):
                t = summary[(summary.dataset == ds) & (summary.category == "all") & (summary.model == m) & (summary.signal == sig)
                            & (summary.region == rn) & (summary.condition == "clean")].set_index("metric")
                if "auroc" not in t.index:
                    continue
                a, br = t.loc["auroc"], t.loc["bad_rate"]
                L.append(f"| {ds} | {rn} | {m} | {sig} | {fmt(a['mean'], a.ci_lo, a.ci_hi)} | {br['mean']:.3f} | {a.n_images} |")
    L += ["", "## AUSE (sparsification, whole image; lower is better; random ordering for reference)", "",
          "| dataset | model | signal | condition | AUSE | AUSE random |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        for sig in (["D", "U"] if m == "marigold" else ["D"]):
            for c in ("clean", "dark_k0.03"):
                t = summary[(summary.dataset == "all") & (summary.model == m) & (summary.signal == sig) & (summary.region == "whole")
                            & (summary.condition == c)].set_index("metric")
                if "ause" not in t.index:
                    continue
                a, r = t.loc["ause"], t.loc["ause_random"]
                L.append(f"| all | {m} | {sig} | {c} | {fmt(a['mean'], a.ci_lo, a.ci_hi, 4)} | {fmt(r['mean'], r.ci_lo, r.ci_hi, 4)} |")
    L.append("")
    path.write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--datasets", nargs="+", default=["booster", "mirror3d_nyu", "nyu_control"])
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cpu", help="unused; runs on CPU")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    proc, res = REPO / cfg["paths"]["processed"], REPO / cfg["paths"]["results"]
    ids = {ds: pd.read_csv(proc / ds / "index.csv", dtype={"sample_id": str}).sample_id.tolist()[:args.limit]
           for ds in args.datasets}
    jobs = [(cfg, ds, sid, args.conditions, args.overwrite) for ds in args.datasets for sid in ids[ds]]
    errors = []
    with Pool(args.workers) as pool:
        for e in tqdm(pool.imap_unordered(process, jobs), total=len(jobs), desc="images"):
            errors += e
    for e in errors:
        print("SKIP", e)

    df, cv = load_all(args.datasets, args.conditions, ids)
    df[["dataset", "sample_id", "category", "condition", "model", "signal", "region", "metric", "value"]].to_csv(
        res / "disagreement.csv", index=False)
    summary = summarize(df, cfg)
    summary.to_csv(res / "disagreement_summary.csv", index=False)
    mean_curves(cv).to_csv(res / "disagreement_curves.csv", index=False)
    h4t, h4v = h4(summary)
    h4t.to_csv(res / "hypothesis_H4.csv", index=False)
    write_md(summary, h4t, h4v, res / "disagreement.md")
    print(f"disagreement.csv: {len(df)} rows; skipped {len(errors)}; H4: {h4v}")


if __name__ == "__main__":
    main()
