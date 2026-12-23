"""Shared data loading, splitting, feature engineering and metrics.

Everything the paper reports must come out of run_experiments.py, which uses
only the functions in this file and models.py.  Nothing here contains any
hard-coded result.
"""
from __future__ import annotations

import glob
import logging
import platform
import resource
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

log = logging.getLogger("ids")

# --------------------------------------------------------------------------
# Dataset descriptions.  Check the column names against YOUR csv files.
# --------------------------------------------------------------------------
DATASETS = {
    "cicids2017": dict(
        label_col="Label", cat_col="Label", benign={"benign"},
        drop=["Flow ID", "Source IP", "Destination IP", "Timestamp",
              "Source Port", "SimillarHTTP", "Unnamed: 0"],
        categorical=[]),
    "unsw-nb15": dict(
        label_col="label", cat_col="attack_cat", benign={"normal"},
        drop=["id", "srcip", "dstip", "sport", "dsport", "stime", "ltime"],
        categorical=["proto", "service", "state"]),
}


@contextmanager
def timer(store: dict, key: str):
    t = time.perf_counter()
    yield
    store[key] = store.get(key, 0.0) + time.perf_counter() - t


def peak_mem_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def hardware_info() -> dict:
    mem = None
    try:
        with open("/proc/meminfo") as f:
            mem = round(int(f.readline().split()[1]) / 1024 / 1024, 1)
    except Exception:
        pass
    import os
    return dict(platform=platform.platform(), python=platform.python_version(),
                cpu_count=os.cpu_count(), ram_gb=mem,
                processor=platform.processor())


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_dataset(name: str, path_glob: str, max_rows: int | None = None,
                 seed: int = 0, dedup: bool = True):
    """Return X (DataFrame), y (0/1 array), cat (attack category strings)."""
    cfg = DATASETS[name]
    files = sorted(glob.glob(path_glob))
    if not files:
        raise FileNotFoundError(f"no files match {path_glob!r}")
    df = pd.concat([pd.read_csv(f, encoding="latin1", low_memory=False)
                    for f in files], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    n_raw = len(df)

    cat = (df[cfg["cat_col"]].astype(str).str.lower()
           .str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
           .replace({"nan": "normal", "": "normal", "backdoors": "backdoor"}))
    benign = set(cfg["benign"]) | {"normal"}
    if cfg["label_col"] != cfg["cat_col"]:
        y = df[cfg["label_col"]].astype(int).to_numpy()
    else:
        y = (~cat.isin(benign)).astype(int).to_numpy()

    drop = [c for c in cfg["drop"] + [cfg["label_col"], cfg["cat_col"]]
            if c in df.columns]
    X = df.drop(columns=drop)
    for c in X.columns:
        if c not in cfg["categorical"]:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    keep = ~X.isna().any(axis=1).to_numpy()
    X, y, cat = X[keep], y[keep], cat[keep].to_numpy()
    n_clean = len(X)

    if dedup:  # exact duplicate flows leak between random splits
        keep = ~X.duplicated().to_numpy()
        X, y, cat = X[keep], y[keep], cat[keep]
    n_dedup = len(X)
    X = X.loc[:, X.nunique() > 1]          # drop constant columns

    if max_rows and len(X) > max_rows:     # stratified by category
        rng = np.random.default_rng(seed)
        sel = []
        frac = max_rows / len(X)
        for c in np.unique(cat):
            ix = np.where(cat == c)[0]
            k = min(len(ix), max(50, int(round(len(ix) * frac))))
            sel.append(rng.choice(ix, k, replace=False))
        sel = np.sort(np.concatenate(sel))
        X, y, cat = X.iloc[sel], y[sel], cat[sel]

    X = X.reset_index(drop=True)
    log.info("[%s] raw=%d after_cleaning=%d after_dedup=%d used=%d "
             "attack_fraction=%.4f n_features=%d", name, n_raw, n_clean,
             n_dedup, len(X), y.mean(), X.shape[1])
    log.info("[%s] category counts: %s", name,
             dict(zip(*np.unique(cat, return_counts=True))))
    return X, y, cat


def split(y, cat, seed):
    """Stratified 70/15/15 split -> index arrays (train, val, test)."""
    idx = np.arange(len(y))
    vc = pd.Series(cat).value_counts()
    strat = cat if vc.min() >= 4 else y
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=strat,
                               random_state=seed)
    s2 = np.asarray(strat)[tmp]
    if pd.Series(s2).value_counts().min() < 2:
        s2 = y[tmp]
    va, te = train_test_split(tmp, test_size=0.50, stratify=s2,
                              random_state=seed)
    return tr, va, te


# --------------------------------------------------------------------------
# Feature engineering (all components fitted on the training split only)
# --------------------------------------------------------------------------
class FeatureBuilder:
    """scale -> [entropy filter] -> [behavioural profile] -> [PCA].

    entropy_k    : keep the k features with the highest mutual information
                   (information gain, an entropy-based criterion) with the
                   label.  None = disabled.
    profiling    : append per-flow deviation from the BENIGN profile of the
                   top-`profile_k` features: mean |z|, max |z|, share of
                   features with |z|>3.  No user/IP identifiers are needed.
    pca_var      : fraction of variance kept by PCA.  None = disabled.
    """

    def __init__(self, categorical=(), entropy_k=None, profiling=False,
                 pca_var=None, profile_k=10, seed=0, mi_sample=30000):
        self.categorical = list(categorical)
        self.entropy_k, self.profiling = entropy_k, profiling
        self.pca_var, self.profile_k = pca_var, profile_k
        self.seed, self.mi_sample = seed, mi_sample

    def _base(self, X):
        M = X[self.num_cols].to_numpy(dtype=float)
        if self.cat_cols:
            C = self.enc.transform(X[self.cat_cols].astype(str))
            M = np.hstack([M, C])
        return M

    def _scale(self, X):
        return np.clip(self.scaler.transform(self._base(X)), -10, 10)

    def fit(self, X, y):
        self.num_cols = [c for c in X.columns if c not in self.categorical]
        self.cat_cols = [c for c in self.categorical if c in X.columns]
        if self.cat_cols:
            self.enc = OrdinalEncoder(handle_unknown="use_encoded_value",
                                      unknown_value=-1).fit(
                X[self.cat_cols].astype(str))
        M = self._base(X)
        self.scaler = StandardScaler().fit(M)
        Z = np.clip(self.scaler.transform(M), -10, 10)
        self.sel = np.arange(Z.shape[1])
        if self.entropy_k or self.profiling:
            rng = np.random.default_rng(self.seed)
            s = rng.choice(len(Z), min(self.mi_sample, len(Z)), replace=False)
            self.mi = mutual_info_classif(Z[s], y[s], random_state=self.seed)
        if self.entropy_k:
            self.sel = np.sort(np.argsort(self.mi)[::-1][:self.entropy_k])
            Z = Z[:, self.sel]
        if self.profiling:
            top = np.argsort(self.mi)[::-1][:self.profile_k]
            self.prof_cols = top
            B = np.clip(self.scaler.transform(M), -10, 10)[:, top][y == 0]
            self.prof_mu = B.mean(0)
            self.prof_sd = np.maximum(B.std(0), 1e-6)
            Z = np.hstack([Z, self._profile(
                np.clip(self.scaler.transform(M), -10, 10))])
        if self.pca_var:
            self.pca = PCA(n_components=self.pca_var, svd_solver="full",
                           random_state=self.seed).fit(Z)
        return self

    def _profile(self, Zfull):
        d = np.abs((Zfull[:, self.prof_cols] - self.prof_mu) / self.prof_sd)
        return np.column_stack([d.mean(1), d.max(1), (d > 3).mean(1)])

    def transform(self, X):
        Zfull = self._scale(X)
        Z = Zfull[:, self.sel]
        if self.profiling:
            Z = np.hstack([Z, self._profile(Zfull)])
        if self.pca_var:
            Z = self.pca.transform(Z)
        return Z

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def metrics(y, pred, score=None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    n = tn + fp + fn + tp
    sd = lambda a, b: float(a / b) if b else float("nan")
    out = dict(n_test=int(n), n_attack=int(tp + fn), n_normal=int(tn + fp),
               TP=int(tp), FN=int(fn), FP=int(fp), TN=int(tn),
               accuracy=sd(tp + tn, n), precision=sd(tp, tp + fp),
               recall=sd(tp, tp + fn), f1=sd(2 * tp, 2 * tp + fp + fn),
               fpr=sd(fp, fp + tn),
               macro_f1=float(f1_score(y, pred, average="macro")),
               mcc=float(matthews_corrcoef(y, pred)))
    if score is not None and len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, score))
        out["pr_auc"] = float(average_precision_score(y, score))
    return out
