#!/usr/bin/env python3
"""Cross-dataset validation (editor point 4).

UNSW-NB15 and CICIDS2017 share no feature set, so eight flow-level features
that both describe are mapped by hand:
  duration (s), packets fwd/bwd, bytes fwd/bwd, mean packet size fwd/bwd,
  packets per second.
Train + validate on dataset A (stratified 70/15 split of A), test on ALL of B.
Thresholds (alpha, tau) are chosen on A's validation split only.
Both directions, several seeds.  Output: <out>/cross_runs.csv, cross_summary.csv
"""
import argparse, os, types
import numpy as np, pandas as pd
import common as C, models as M
from sklearn.preprocessing import StandardScaler

MAP = {
    "unsw-nb15": dict(dur=("dur", 1.0), pk_f="spkts", pk_b="dpkts", by_f="sbytes",
                      by_b="dbytes", mean_f="smean", mean_b="dmean", pps="rate"),
    "cicids2017": dict(dur=("Flow Duration", 1e-6), pk_f="Total Fwd Packets",
                       pk_b="Total Backward Packets", by_f="Total Length of Fwd Packets",
                       by_b="Total Length of Bwd Packets",
                       mean_f="Fwd Packet Length Mean", mean_b="Bwd Packet Length Mean",
                       pps="Flow Packets/s"),
}

def common(X, name):
    m = MAP[name]; out = pd.DataFrame(index=X.index)
    for k, v in m.items():
        col, scale = (v if isinstance(v, tuple) else (v, 1.0))
        out[k] = pd.to_numeric(X[col], errors="coerce") * scale
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)

def prep(A):                       # log transform: sizes/rates are heavy tailed
    return np.log1p(np.clip(A.to_numpy(float), 0, None))

ap = argparse.ArgumentParser()
ap.add_argument("--unsw", required=True); ap.add_argument("--cic", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=5)
a = ap.parse_args()
args = types.SimpleNamespace(trees=200, depth=20, ae_epochs=100, latent=32)
data = {}
for name, path in (("unsw-nb15", a.unsw), ("cicids2017", a.cic)):
    X, y, cat = C.load_dataset(name, path, None, seed=0)
    data[name] = (prep(common(X, name)), y, cat)
rows = []
for src, dst in (("unsw-nb15", "cicids2017"), ("cicids2017", "unsw-nb15")):
    Xs, ys, cs = data[src]; Xd, yd, _ = data[dst]
    for seed in range(a.seeds):
        tr, va, _ = C.split(ys, cs, seed)
        sc = StandardScaler().fit(Xs[tr])
        Z = lambda X: np.clip(sc.transform(X), -10, 10)
        Ztr, Zva, Zd = Z(Xs[tr]), Z(Xs[va]), Z(Xd)
        timing = {}
        rf, ae = M.fit_rf_ae(Ztr, ys[tr], args, seed, timing)
        s = M.Scorer(rf, ae, Zva)
        pv, ev = s(Zva); params, _ = M.select_params(pv, ev, ys[va])
        pd_, ed = s(Zd)
        for meth, (pred, score) in M.predict_all(pd_, ed, params).items():
            r = dict(train=src, test=dst, seed=seed, method=meth)
            r.update(C.metrics(yd, pred, score)); rows.append(r)
        # in-domain reference on the held-out part of the source dataset
        _, _, te = C.split(ys, cs, seed)
        pt, et = s(Z(Xs[te]))
        for meth, (pred, score) in M.predict_all(pt, et, params).items():
            if meth in ("rf_only", "hybrid_gated"):
                r = dict(train=src, test=src + " (in-domain, 8 features)", seed=seed, method=meth)
                r.update(C.metrics(ys[te], pred, score)); rows.append(r)
        print(src, "->", dst, "seed", seed, flush=True)
os.makedirs(a.out, exist_ok=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "cross_runs.csv"), index=False)
g = df.groupby(["train", "test", "method"])[["accuracy", "precision", "recall", "f1", "fpr", "roc_auc"]]
summ = g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)
summ.to_csv(os.path.join(a.out, "cross_summary.csv"))
print(summ.to_string())
