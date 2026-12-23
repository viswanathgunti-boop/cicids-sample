#!/usr/bin/env python3
"""All accuracy-type experiments requested by the editor (points 1-4).

Example
-------
python run_experiments.py --dataset unsw-nb15 \
    --data "/data/UNSW_NB15_*set.csv" --seeds 10 --out results/unsw

Outputs (in --out):  see README.md, section "What each file answers".
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from itertools import product

import joblib
import numpy as np
import pandas as pd
from scipy import stats

import common as C
import models as M

log = logging.getLogger("ids")


# --------------------------------------------------------------------------
def fit_eval(X, y, cat, tr, va, te, fb_kw, args, seed, exclude=None,
             baselines=False):
    """Fit one full pipeline; return predictions for the test split."""
    if exclude is not None:            # unseen-category training set
        tr = tr[cat[tr] != exclude]
        va = va[cat[va] != exclude]
    timing = {}
    fb = C.FeatureBuilder(categorical=C.DATASETS[args.dataset]["categorical"],
                          seed=seed, **fb_kw)
    with C.timer(timing, "train_features_s"):
        Ztr = fb.fit_transform(X.iloc[tr], y[tr])
    Zva, Zte = fb.transform(X.iloc[va]), fb.transform(X.iloc[te])
    rf, ae = M.fit_rf_ae(Ztr, y[tr], args, seed, timing)
    sc = M.Scorer(rf, ae, Zva, norm=args.norm)
    p_va, e_va = sc(Zva)
    params, grids = M.select_params(p_va, e_va, y[va])
    p_te, e_te = sc(Zte, timing)
    res = M.predict_all(p_te, e_te, params)
    if baselines:
        res.update(M.run_baselines(Ztr, y[tr], Zva, y[va], Zte, seed))
    timing["peak_mem_mb"] = C.peak_mem_mb()
    timing["n_features_in"] = Ztr.shape[1]
    timing["frac_forwarded_to_ae"] = float((p_te >= 0.5).mean())
    return dict(res=res, params=params, grids=grids, timing=timing, fb=fb,
                sc=sc, rf=rf, ae=ae, p=p_te, e=e_te, p_va=p_va, e_va=e_va,
                Zte=Zte)


def rows_from(res, y, extra):
    rows = []
    for name, (pred, score) in res.items():
        r = dict(extra); r["method"] = name
        r.update(C.metrics(y, pred, score)); rows.append(r)
    return rows


def mean_std(df, group, cols):
    g = df.groupby(group)[cols]
    m, s = g.mean(), g.std(ddof=1)
    out = m.copy().astype(object)
    for c in cols:
        out[c] = [f"{a:.4f} ± {b:.4f}" if pd.notna(b) else f"{a:.4f}"
                  for a, b in zip(m[c], s[c])]
    return out.reset_index()


METRIC_COLS = ["accuracy", "precision", "recall", "f1", "fpr", "macro_f1",
               "mcc", "roc_auc", "pr_auc"]


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(C.DATASETS))
    ap.add_argument("--data", required=True, help="csv glob")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=None,
                    help="stratified subsample (state this in the paper!)")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--ablation-seeds", type=int, default=5)
    ap.add_argument("--loco-seeds", type=int, default=3)
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--ae-epochs", type=int, default=100)
    ap.add_argument("--latent", type=int, default=32)
    ap.add_argument("--entropy-k", type=int, default=0,
                    help="features kept by entropy filter (0 = half)")
    ap.add_argument("--pca-var", type=float, default=0.95)
    ap.add_argument("--norm", choices=["minmax", "robust"], default="minmax")
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--skip", nargs="*", default=[],
                    choices=["ablation", "loco", "sensitivity"])
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(
                            os.path.join(args.out, "run.log")),
                            logging.StreamHandler(sys.stdout)])
    log.info("args: %s", vars(args))
    log.info("hardware: %s", C.hardware_info())
    import sklearn
    log.info("versions: numpy=%s pandas=%s sklearn=%s", np.__version__,
             pd.__version__, sklearn.__version__)

    X, y, cat = C.load_dataset(args.dataset, args.data, args.max_rows, seed=0)
    k = args.entropy_k or max(5, X.shape[1] // 2)
    FULL = dict(entropy_k=k, profiling=True, pca_var=args.pca_var)

    # ---------------- 1. main results, repeated runs --------------------
    main_rows, cost_rows, sel = [], [], []
    for seed in range(args.seeds):
        tr, va, te = C.split(y, cat, seed)
        log.info("seed %d sizes train/val/test = %d/%d/%d test_attack_frac=%.4f",
                 seed, len(tr), len(va), len(te), y[te].mean())
        r = fit_eval(X, y, cat, tr, va, te, FULL, args, seed,
                     baselines=not args.no_baselines)
        main_rows += rows_from(r["res"], y[te], dict(seed=seed))
        cost_rows.append(dict(seed=seed, **r["timing"]))
        sel.append(dict(seed=seed, **{k_: ([float(x) for x in v]
                                           if isinstance(v, tuple) else v)
                                      for k_, v in r["params"].items()},
                        ae_norm_lo=r["sc"].lo, ae_norm_hi=r["sc"].hi))
        if seed == 0:
            np.savez_compressed(
                os.path.join(args.out, "predictions_seed0.npz"),
                y=y[te], cat=cat[te], p_rf=r["p"], e_norm=r["e"],
                **{f"pred_{m}": v[0] for m, v in r["res"].items()},
                **{f"score_{m}": v[1] for m, v in r["res"].items()
                   if v[1] is not None})
            joblib.dump(dict(fb=r["fb"], rf=r["rf"], ae=r["ae"],
                             lo=r["sc"].lo, hi=r["sc"].hi,
                             params=r["params"], dataset=args.dataset),
                        os.path.join(args.out, "model_seed0.joblib"))
            if "sensitivity" not in args.skip:
                g = pd.DataFrame(r["grids"])
                # test-set view of the same grid (selection used val only)
                tf1, tfpr = [], []
                for row in g.itertuples():
                    fn = M.gated if row.method == "gated" else M.direct
                    f1, fpr = M._f1_fpr(y[te], fn(r["p"], r["e"], row.alpha,
                                                  row.tau)[0])
                    tf1.append(f1); tfpr.append(fpr)
                g["test_f1"], g["test_fpr"] = tf1, tfpr
                g.to_csv(os.path.join(args.out, "sensitivity_grid_seed0.csv"),
                         index=False)
    main = pd.DataFrame(main_rows)
    main.to_csv(os.path.join(args.out, "main_runs.csv"), index=False)
    cols = [c for c in METRIC_COLS if c in main]
    mean_std(main, "method", cols).to_csv(
        os.path.join(args.out, "main_summary.csv"), index=False)
    pd.DataFrame(cost_rows).to_csv(os.path.join(args.out, "cost.csv"),
                                   index=False)
    pd.DataFrame(sel).to_csv(os.path.join(args.out, "selected_params.csv"),
                             index=False)
    main[main.seed == 0].to_csv(os.path.join(args.out,
                                             "confusion_seed0.csv"), index=False)

    # ---------------- 2. significance ------------------------------------
    ref = "hybrid_gated"
    srows = []
    d0 = np.load(os.path.join(args.out, "predictions_seed0.npz"))
    yy = d0["y"]
    for m in main.method.unique():
        if m == ref:
            continue
        a = main[main.method == ref].set_index("seed")["f1"]
        b = main[main.method == m].set_index("seed")["f1"]
        diff = (a - b).dropna()
        row = dict(compared_with=m, mean_f1_diff=float(diff.mean()),
                   n_seeds=len(diff))
        if len(diff) >= 5 and diff.abs().sum() > 0:
            row["wilcoxon_p"] = float(stats.wilcoxon(diff).pvalue)
            row["paired_t_p"] = float(stats.ttest_rel(a.loc[diff.index],
                                                      b.loc[diff.index]).pvalue)
        key = f"pred_{m}"
        if key in d0.files:
            ca = d0[f"pred_{ref}"] == yy
            cb = d0[key] == yy
            n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
            row["mcnemar_b_ref_only_correct"] = n01
            row["mcnemar_c_other_only_correct"] = n10
            row["mcnemar_exact_p_seed0"] = (
                float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
                if n01 + n10 else 1.0)
        srows.append(row)
    pd.DataFrame(srows).to_csv(os.path.join(args.out, "significance.csv"),
                               index=False)
    log.info("NOTE: Wilcoxon with <6 seeds cannot reach p<0.05; use >=10.")

    # ---------------- 3. ablation of each component -----------------------
    if "ablation" not in args.skip:
        cfgs = {
            "none (scaled features only)": dict(),
            "+entropy only": dict(entropy_k=k),
            "+profiling only": dict(profiling=True),
            "+PCA only": dict(pca_var=args.pca_var),
            "entropy+profiling+PCA (full)": FULL,
            "full - entropy": dict(profiling=True, pca_var=args.pca_var),
            "full - profiling": dict(entropy_k=k, pca_var=args.pca_var),
            "full - PCA": dict(entropy_k=k, profiling=True),
        }
        arows = []
        for seed in range(args.ablation_seeds):
            tr, va, te = C.split(y, cat, seed)
            for name, kw in cfgs.items():
                log.info("ablation seed=%d cfg=%s", seed, name)
                r = fit_eval(X, y, cat, tr, va, te, kw, args, seed)
                keep = {m: r["res"][m] for m in
                        ("rf_only", "ae_only", "hybrid_gated",
                         "hybrid_direct_fusion")}
                arows += rows_from(keep, y[te], dict(seed=seed, config=name,
                                   n_features=r["timing"]["n_features_in"],
                                   train_s=r["timing"]["train_rf_s"] +
                                   r["timing"]["train_ae_s"]))
        ab = pd.DataFrame(arows)
        ab.to_csv(os.path.join(args.out, "ablation_runs.csv"), index=False)
        mean_std(ab, ["config", "method"], [c for c in METRIC_COLS if c in ab]
                 ).to_csv(os.path.join(args.out, "ablation_summary.csv"),
                          index=False)

    # ---------------- 4. leave-one-attack-category-out --------------------
    if "loco" not in args.skip:
        lrows = []
        cats = [c for c in np.unique(cat) if c != "normal" and
                c not in C.DATASETS[args.dataset]["benign"]]
        for seed in range(args.loco_seeds):
            tr, va, te = C.split(y, cat, seed)
            for c in cats:
                if (cat[te] == c).sum() < 10:
                    log.info("LOCO skip %s (too few test records)", c)
                    continue
                log.info("LOCO seed=%d held-out=%s", seed, c)
                r = fit_eval(X, y, cat, tr, va, te, FULL, args, seed,
                             exclude=c)
                unseen, normal = cat[te] == c, y[te] == 0
                for m, (pred, _) in r["res"].items():
                    lrows.append(dict(
                        seed=seed, held_out=c, method=m,
                        n_unseen_test=int(unseen.sum()),
                        detection_rate=float(pred[unseen].mean()),
                        fpr_on_normal=float(pred[normal].mean())))
        lo = pd.DataFrame(lrows)
        lo.to_csv(os.path.join(args.out, "loco_runs.csv"), index=False)
        (lo.groupby(["held_out", "method"])[["detection_rate", "fpr_on_normal"]]
         .agg(["mean", "std"]).round(4)
         .to_csv(os.path.join(args.out, "loco_summary.csv")))

    json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"),
              indent=2)
    log.info("done -> %s", args.out)


if __name__ == "__main__":
    main()
