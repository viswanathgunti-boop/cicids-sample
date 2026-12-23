"""Random Forest, Autoencoder, the three fusion strategies and baselines."""
from __future__ import annotations

import logging
import time

import numpy as np
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                              RandomForestClassifier)
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier, MLPRegressor

log = logging.getLogger("ids")

ALPHAS = np.round(np.arange(0.3, 0.91, 0.1), 2)
TAUS = np.round(np.linspace(0.05, 0.95, 19), 3)


def recon_error(ae, Z):
    return ((Z - ae.predict(Z)) ** 2).sum(axis=1)


def fit_rf_ae(Ztr, ytr, args, seed, timing):
    rf = RandomForestClassifier(n_estimators=args.trees, max_depth=args.depth,
                                n_jobs=-1, random_state=seed)
    t = time.perf_counter(); rf.fit(Ztr, ytr)
    timing["train_rf_s"] = time.perf_counter() - t
    ae = MLPRegressor(hidden_layer_sizes=(128, args.latent, 128),
                      activation="relu", solver="adam", batch_size=64,
                      learning_rate_init=0.001, max_iter=args.ae_epochs,
                      early_stopping=True, n_iter_no_change=10,
                      random_state=seed)
    t = time.perf_counter(); ae.fit(Ztr[ytr == 0], Ztr[ytr == 0])
    timing["train_ae_s"] = time.perf_counter() - t
    return rf, ae


class Scorer:
    """Turns raw features into (P_RF, normalised AE error)."""

    def __init__(self, rf, ae, Zva, norm="minmax"):
        self.rf, self.ae, self.norm = rf, ae, norm
        e = recon_error(ae, Zva)
        if norm == "minmax":                  # as written in the paper
            self.lo, self.hi = float(e.min()), float(e.max())
        else:                                 # robust to heavy tails
            self.lo, self.hi = [float(v) for v in np.percentile(e, [0.5, 99.5])]

    def __call__(self, Z, timing=None):
        t = time.perf_counter(); p = self.rf.predict_proba(Z)[:, 1]
        t1 = time.perf_counter(); e = recon_error(self.ae, Z)
        t2 = time.perf_counter()
        if timing is not None:
            timing["infer_rf_s"] = t1 - t
            timing["infer_ae_all_s"] = t2 - t1
        en = np.clip((e - self.lo) / max(self.hi - self.lo, 1e-12), 0, 1)
        return p, en


# ---- decision rules -------------------------------------------------------
def gated(p, en, alpha, tau):
    """Paper's two-stage rule: AE only sees RF attack candidates."""
    cand = p >= 0.5
    s = alpha * p + (1 - alpha) * en
    pred = (cand & (s >= tau)).astype(int)
    score = np.where(cand, s, p - 1.0)    # non-candidates rank below candidates
    return pred, score


def direct(p, en, alpha, tau):
    """Direct score fusion on every record (no gate)."""
    s = alpha * p + (1 - alpha) * en
    return (s >= tau).astype(int), s


def rescue(p, en, alpha, tau, theta):
    """Gated rule + AE alone may flag records the RF called normal."""
    pg, _ = gated(p, en, alpha, tau)
    return np.maximum(pg, ((p < 0.5) & (en >= theta)).astype(int))


def _f1_fpr(y, pred):
    f1 = f1_score(y, pred, zero_division=0)
    fpr = ((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)
    return f1, fpr


def select_params(p, en, y):
    """Choose alpha, tau (gated), alpha, tau (direct), theta_ae, theta_rescue
    on the VALIDATION split only.  Also returns the full grids."""
    grids = []
    best = {}
    for name, fn in (("gated", gated), ("direct", direct)):
        b = (-1, 9, None)
        for a in ALPHAS:
            for t in TAUS:
                f1, fpr = _f1_fpr(y, fn(p, en, a, t)[0])
                grids.append(dict(method=name, alpha=a, tau=t, val_f1=f1,
                                  val_fpr=fpr))
                if (f1, -fpr) > (b[0], -b[1]):
                    b = (f1, fpr, (a, t))
        best[name] = b[2]
    # AE-only threshold
    cand = np.unique(np.quantile(en, np.linspace(0.5, 0.999, 120)))
    th = max(cand, key=lambda t: f1_score(y, (en >= t).astype(int),
                                          zero_division=0))
    best["ae_theta"] = float(th)
    # rescue threshold (alpha, tau of gated fixed)
    a, t = best["gated"]
    th_r = max(cand, key=lambda x: f1_score(
        y, rescue(p, en, a, t, x), zero_division=0))
    best["rescue_theta"] = float(th_r)
    return best, grids


def predict_all(p, en, params):
    """Return {method: (pred, score)} for the RF/AE/hybrid family."""
    ag, tg = params["gated"]
    ad, td = params["direct"]
    out = {
        "rf_only": ((p >= 0.5).astype(int), p),
        "ae_only": ((en >= params["ae_theta"]).astype(int), en),
        "hybrid_gated": gated(p, en, ag, tg),
        "hybrid_direct_fusion": direct(p, en, ad, td),
        "hybrid_rescue": (rescue(p, en, ag, tg, params["rescue_theta"]), None),
    }
    return out


# ---- baselines ------------------------------------------------------------
def run_baselines(Ztr, ytr, Zva, yva, Zte, seed, use_xgb=True):
    out = {}
    try:
        if not use_xgb:
            raise ImportError
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                          n_jobs=-1, random_state=seed, eval_metric="logloss")
        name = "xgboost"
    except ImportError:
        m = HistGradientBoostingClassifier(max_iter=300, random_state=seed)
        name = "hist_gradient_boosting"
    m.fit(Ztr, ytr)
    pr = m.predict_proba(Zte)[:, 1]
    out[name] = ((pr >= 0.5).astype(int), pr)

    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True,
                        max_iter=100, random_state=seed).fit(Ztr, ytr)
    pr = mlp.predict_proba(Zte)[:, 1]
    out["mlp_dnn"] = ((pr >= 0.5).astype(int), pr)

    iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)
    iso.fit(Ztr[ytr == 0])
    sv, st = -iso.score_samples(Zva), -iso.score_samples(Zte)
    cands = np.quantile(sv, np.linspace(0.5, 0.999, 100))
    th = max(cands, key=lambda t: f1_score(yva, (sv >= t).astype(int),
                                           zero_division=0))
    out["isolation_forest"] = ((st >= th).astype(int), st)
    return out
