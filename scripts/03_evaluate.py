"""Phase 3: align cached predictions to GT, compute per-image metrics, aggregate with image-level bootstrap.

Outputs (results/):
  metrics.csv   long format: dataset, sample_id, category, condition, model, align_variant, region, metric, value
  eval_skipped.csv   samples skipped (too few fit pixels)
  summary.csv   mean + 95% bootstrap CI over images per (dataset, category, model, condition, variant, region, metric)
  summary.md    readable tables + hypothesis checks H1 and H2 (decision rules stated in the file)

Resume: rows already in metrics.csv (same dataset, sample, model, condition) are kept and not recomputed.

Usage: python scripts/03_evaluate.py [--models ...] [--datasets ...] [--conditions ...] [--limit N] [--overwrite]
"""
import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm

from depthfail.align import fit_mask, to_depth, variants_for
from depthfail.config import REPO, load_config
from depthfail.data.common import load_sample
from depthfail.metrics import bootstrap_mean_ci, bootstrap_ratio_ci, image_metrics, regions

KEY = ["dataset", "sample_id", "model", "condition"]
GROUP = ["dataset", "category", "model", "condition", "align_variant", "region", "metric"]
MODELS = ["dav2", "marigold", "depthpro"]
CONDITIONS = ["clean", "dark_k0.3", "dark_k0.1", "dark_k0.03"]


def evaluate(cfg, models, datasets, conditions, limit, done):
    proc, cache = REPO / cfg["paths"]["processed"], REPO / cfg["paths"]["cache"]
    dr = cfg["depth_range"]
    rows, skipped = [], []
    for ds in datasets:
        ids = pd.read_csv(proc / ds / "index.csv", dtype={"sample_id": str}).sample_id.tolist()[:limit]
        for sid in tqdm(ids, desc=ds):
            s = None
            for m in models:
                for c in conditions:
                    f = cache / m / ds / f"{sid}__{c}.npz"
                    if (ds, sid, m, c) in done or not f.exists():
                        continue
                    if s is None:
                        s = load_sample(proc / ds / f"{sid}.npz")
                    with np.load(f) as z:
                        pred, space = z["pred"], str(z["space"])
                        unc = z["extras_uncertainty"] if "extras_uncertainty" in z.files else None
                    if unc is not None:
                        unc_rows = [(rn, "uncertainty", float(unc[rm].mean()) if rm.sum() >= cfg["regions"]["min_region_pixels"] else np.nan)
                                    for rn, rm in regions(s, cfg["regions"]["erode_px"], cfg["regions"]["dilate_px"]).items()]
                    for v in variants_for(space):
                        fit = None if v == "none" else fit_mask(s.valid, s.hard_mask, v, cfg["align"]["exclude_dilate_px"])
                        if fit is not None and fit.sum() < cfg["align"]["min_fit_pixels"]:
                            skipped.append(dict(dataset=ds, sample_id=sid, model=m, condition=c, align_variant=v,
                                                n_fit=int(fit.sum()), reason="too few fit pixels"))
                            continue
                        depth, info = to_depth(pred, space, s.depth, fit, v, dr["min"], dr["max"])
                        base = dict(dataset=ds, sample_id=sid, category=s.category, condition=c, model=m, align_variant=v)
                        for region, metric, value in image_metrics(s, depth, cfg) + (unc_rows if unc is not None else []):
                            rows.append(base | dict(region=region, metric=metric, value=value))
                        for k in ("s", "t", "n_fit"):
                            rows.append(base | dict(region="fit", metric=f"align_{k}", value=info[k]))
    return pd.DataFrame(rows), pd.DataFrame(skipped)


def summarize(df, cfg):
    b = cfg["bootstrap"]
    d = df[~df.metric.isin(["n_pixels", "reflection_n_pixels"]) & (df.region != "fit")]
    d = pd.concat([d, d.assign(category="all")], ignore_index=True)  # pooled over categories, per dataset
    out = []
    for key, g in d.groupby(GROUP, sort=True):
        mean, lo, hi, n = bootstrap_mean_ci(g.value.values, b["n"], b["seed"])
        out.append(dict(zip(GROUP, key)) | dict(mean=mean, ci_lo=lo, ci_hi=hi, n_images=n))
    return pd.DataFrame(out)


def wide(df, region, metric):
    d = df[(df.region == region) & (df.metric == metric)]
    return d.set_index(["dataset", "category", "model", "condition", "align_variant", "sample_id"]).value


def hypothesis_tables(df, cfg):
    """H1: AbsRel(hard_interior) / AbsRel(rest), ratio of means over paired images.
    H2: behind share = behind_rate / (behind_rate + infront_rate) in hard_interior, ratio of means over images."""
    b = cfg["bootstrap"]
    hard_abs, rest_abs = wide(df, "hard_interior", "absrel"), wide(df, "rest", "absrel")
    beh, inf = wide(df, "hard_interior", "behind_rate"), wide(df, "hard_interior", "infront_rate")
    j1 = pd.concat([hard_abs.rename("num"), rest_abs.rename("den")], axis=1)
    j2 = pd.concat([beh.rename("num"), (beh + inf).rename("den")], axis=1)
    res = {}
    for name, j in (("H1", j1), ("H2", j2)):
        rows = []
        for key, g in j.groupby(level=[0, 1, 2, 3, 4]):
            if key[1] not in ("mirror", "glass"):
                continue
            r, lo, hi, n = bootstrap_ratio_ci(g.num.values, g.den.values, b["n"], b["seed"])
            rows.append(dict(zip(["dataset", "category", "model", "condition", "align_variant"], key))
                        | dict(value=r, ci_lo=lo, ci_hi=hi, n_images=n))
        res[name] = pd.DataFrame(rows)
    return res


LEVELS = ["clean", "dark_k0.3", "dark_k0.1", "dark_k0.03"]


def h3_table(df, cfg):
    """Per (dataset, model, quantity): mean per-image change between consecutive darkening levels, whole region,
    fit_outside, with a bootstrap CI over images. quantity = absrel (all models) or uncertainty (marigold)."""
    b = cfg["bootstrap"]
    d = df[(df.region == "whole") & (df.align_variant == "fit_outside") & df.metric.isin(["absrel", "uncertainty"])]
    rows = []
    for (ds, m, q), g in d.groupby(["dataset", "model", "metric"]):
        w = g.pivot_table(index="sample_id", columns="condition", values="value")
        if not set(LEVELS) <= set(w.columns):
            continue
        for a, bb in zip(LEVELS, LEVELS[1:]):
            diff = (w[bb] - w[a]).values
            mean, lo, hi, n = bootstrap_mean_ci(diff, b["n"], b["seed"])
            rows.append(dict(dataset=ds, model=m, quantity=q, step=f"{a}->{bb}", from_mean=w[a].mean(),
                             to_mean=w[bb].mean(), diff=mean, ci_lo=lo, ci_hi=hi, n_images=n))
    return pd.DataFrame(rows)


def h3_verdict(t):
    if t.empty:
        return "inconclusive (darkened predictions missing)"
    need = t[(t.quantity == "absrel") | ((t.quantity == "uncertainty") & (t.model == "marigold"))]
    if (need.ci_hi < 0).any():
        return "not supported"
    if (need["diff"] > 0).all() and len(need[need.quantity == "uncertainty"]):
        return "supported"
    return "inconclusive"


def verdict(t, threshold, models=MODELS):
    t = t.set_index("model").reindex(models)
    if t.value.isna().any() or t.ci_lo.isna().any():
        return "inconclusive (undefined for some model: no data or no wrong pixels)"
    if (t.ci_lo >= threshold).all():
        return "supported"
    if (t.ci_hi < threshold).any():
        return "not supported"
    return "inconclusive"


def fmt(m, lo, hi, nd=3):
    return "n/a" if not np.isfinite(m) else f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def write_md(summary, hyp, skipped, path):
    L = ["# Summary (auto-generated by scripts/03_evaluate.py; do not edit by hand)", "",
         "Means over images with 95% bootstrap CIs over images (1000 resamples, seed 0). "
         "Default alignment `fit_outside` (scale and shift fitted on valid pixels outside the 5 px-dilated hard mask); "
         "Depth Pro is also shown raw (`none`). Condition `clean` unless stated.", ""]
    # hypotheses first
    L += ["## Hypotheses (clean, default alignment)", "",
          "Decision rules (fixed before any results existed): **H1** supported if for all three models the 95% CI lower bound of "
          "AbsRel(hard_interior) / AbsRel(rest) is >= 2; not supported if any model's CI upper bound is < 2; otherwise inconclusive. "
          "**H2** same rule on the behind share of wrong pixels in mirrors, behind_rate / (behind_rate + infront_rate), against 0.5. "
          "Ratios are ratios of means over images.", ""]
    for name, desc, thr, cat_ds in (
            ("H1", "AbsRel(hard_interior) / AbsRel(rest)", 2.0, [("mirror3d_nyu", "mirror"), ("booster", "glass")]),
            ("H2", "behind share in hard_interior", 0.5, [("mirror3d_nyu", "mirror"), ("booster", "glass")])):
        t = hyp[name]
        L += [f"### {name}: {desc}", "", "| dataset | category | model | variant | value [95% CI] | n images |", "|---|---|---|---|---|---|"]
        for ds, cat in cat_ds:
            for v in ("fit_outside", "none"):
                tt = t[(t.dataset == ds) & (t.category == cat) & (t.condition == "clean") & (t.align_variant == v)]
                for _, r in tt.iterrows():
                    L.append(f"| {ds} | {cat} | {r.model} | {v} | {fmt(r.value, r.ci_lo, r.ci_hi, 2)} | {r.n_images} |")
        for ds, cat in cat_ds:
            tt = t[(t.dataset == ds) & (t.category == cat) & (t.condition == "clean") & (t.align_variant == "fit_outside")]
            scope = "mirrors" if cat == "mirror" else "glass"
            if name == "H2" and cat == "glass":
                L.append(f"\n{name} on {ds}/{cat} (not part of H2, which is about mirrors; shown for comparison): {verdict(tt, thr)}")
            else:
                L.append(f"\n**{name} on {scope} ({ds}): {verdict(tt, thr)}**")
        L.append("")
    # main metric tables
    s = summary[summary.condition == "clean"]
    regions = ["hard_interior", "boundary", "rest", "whole"]
    for metric, nd in (("absrel", 3), ("delta1", 3), ("behind_rate", 3), ("infront_rate", 3), ("rmse", 3), ("reflection_rate", 3)):
        regs = ["mirror_interior", "hard_interior"] if metric == "reflection_rate" else regions
        L += [f"## {metric} (clean)", "", "| dataset | category | model | variant | " + " | ".join(regs) + " |",
              "|---|---|---|---|" + "---|" * len(regs)]
        sub = s[(s.metric == metric) & (s.category != "all")]
        for (ds, cat, m, v), g in sub.groupby(["dataset", "category", "model", "align_variant"]):
            if v == "fit_whole":
                continue
            g = g.set_index("region")
            cells = [fmt(*g.loc[r, ["mean", "ci_lo", "ci_hi"]], nd) + f" (n={g.loc[r, 'n_images']})" if r in g.index else "n/a"
                     for r in regs]
            L.append(f"| {ds} | {cat} | {m} | {v} | " + " | ".join(cells) + " |")
        if metric == "reflection_rate":
            L.append("\n(Mirror3D only: needs raw sensor depth inside the mirror.)")
        L.append("")
    h3 = hyp.get("H3", pd.DataFrame())
    L += ["## Low light (RQ3, H3)", "",
          "Decision rule (fixed before any low-light results existed): for each model and dataset, the per-image change in "
          "whole-image AbsRel (`fit_outside`) at each step clean -> k0.3 -> k0.1 -> k0.03 is averaged over images, with a "
          "bootstrap CI. **Supported** if every step's mean change is > 0 for every model and dataset AND Marigold's mean "
          "uncertainty also rises at every step; **not supported** if any such step has its CI entirely below 0; otherwise "
          "inconclusive. Darkening is a simplified sensor model (Poisson shot noise + Gaussian read noise in linear light, "
          "full well 1000 e-, read noise 2 e-, no gain).", ""]
    if not h3.empty:
        L += ["| dataset | model | quantity | " + " | ".join(LEVELS) + " |", "|---|---|---|" + "---|" * len(LEVELS)]
        lv = summary[(summary.region == "whole") & (summary.align_variant == "fit_outside") & (summary.category == "all")
                     & summary.metric.isin(["absrel", "uncertainty"])]
        for (ds, m, q), g in lv.groupby(["dataset", "model", "metric"]):
            g = g.set_index("condition")
            L.append(f"| {ds} | {m} | {q} | " + " | ".join(fmt(*g.loc[c, ["mean", "ci_lo", "ci_hi"]]) if c in g.index else "n/a" for c in LEVELS) + " |")
        L += ["", "Step changes (mean per-image difference [95% CI]):", "",
              "| dataset | model | quantity | " + " | ".join(f"{a}->{b}" for a, b in zip(LEVELS, LEVELS[1:])) + " |", "|---|---|---|---|---|---|"]
        for (ds, m, q), g in h3.groupby(["dataset", "model", "quantity"]):
            g = g.set_index("step")
            L.append(f"| {ds} | {m} | {q} | " + " | ".join(fmt(*g.loc[f"{a}->{b}", ["diff", "ci_lo", "ci_hi"]], 4) for a, b in zip(LEVELS, LEVELS[1:])) + " |")
    L += ["", f"**H3: {h3_verdict(h3)}**", ""]
    L += ["## fit_outside vs fit_whole (clean, AbsRel in hard_interior)", "",
          "| dataset | category | model | fit_outside | fit_whole |", "|---|---|---|---|---|"]
    sub = s[(s.metric == "absrel") & (s.region == "hard_interior") & (s.category != "all")]
    for (ds, cat, m), g in sub.groupby(["dataset", "category", "model"]):
        g = g.set_index("align_variant")
        c = [fmt(*g.loc[v, ["mean", "ci_lo", "ci_hi"]]) if v in g.index else "n/a" for v in ("fit_outside", "fit_whole")]
        L.append(f"| {ds} | {cat} | {m} | {c[0]} | {c[1]} |")
    L += ["", f"Skipped (fewer than min_fit_pixels): {len(skipped)} sample-model-condition-variant combinations "
          "(see results/eval_skipped.csv).", ""]
    path.write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--datasets", nargs="+", default=["booster", "mirror3d_nyu", "nyu_control"])
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cpu", help="unused; evaluation runs on CPU")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = REPO / cfg["paths"]["results"]
    res.mkdir(parents=True, exist_ok=True)
    mpath, spath = res / "metrics.csv", res / "eval_skipped.csv"

    old = pd.DataFrame()
    old_sk = pd.DataFrame()
    if mpath.exists() and not args.overwrite:
        old = pd.read_csv(mpath, dtype={"sample_id": str})
        old_sk = pd.read_csv(spath, dtype={"sample_id": str}) if spath.exists() and spath.stat().st_size > 1 else pd.DataFrame()
    done = set(map(tuple, old[KEY].drop_duplicates().values)) if len(old) else set()
    if len(old_sk):
        done |= set(map(tuple, old_sk[KEY].drop_duplicates().values))
    new, sk = evaluate(cfg, args.models, args.datasets, args.conditions, args.limit, done)
    df = pd.concat([old, new], ignore_index=True)
    skipped = pd.concat([old_sk, sk], ignore_index=True)
    cols = ["dataset", "sample_id", "category", "condition", "model", "align_variant", "region", "metric", "value"]
    df[cols].to_csv(mpath, index=False)
    skipped.to_csv(spath, index=False)
    print(f"metrics.csv: {len(df)} rows ({len(new)} new); skipped: {len(skipped)}")

    summary = summarize(df, cfg)
    summary.to_csv(res / "summary.csv", index=False)
    hyp = hypothesis_tables(df, cfg)
    hyp["H3"] = h3_table(df, cfg)
    for k, t in hyp.items():
        t.to_csv(res / f"hypothesis_{k}.csv", index=False)
    write_md(summary, hyp, skipped, res / "summary.md")
    print("->", res / "summary.csv", res / "summary.md")


if __name__ == "__main__":
    main()
