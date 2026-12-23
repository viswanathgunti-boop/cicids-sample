#!/usr/bin/env python3
"""Regenerates every figure of the paper from the saved predictions.

    python figures.py results/unsw-nb15 [method]      (default: hybrid_gated)

No figure is drawn from typed-in numbers.  The script also CHECKS that the
operating point of the reported confusion matrix lies on the ROC / PR curve
(it must, for a threshold classifier); it stops if it does not.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (auc, average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

out = sys.argv[1]
method = sys.argv[2] if len(sys.argv) > 2 else "hybrid_gated"
d = np.load(f"{out}/predictions_seed0.npz")
y, pred, score = d["y"], d[f"pred_{method}"], d[f"score_{method}"]
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})

tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
tpr, fpr = tp / (tp + fn), fp / (fp + tn)
prec = tp / (tp + fp) if tp + fp else float("nan")

# ---- confusion matrix ------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.4, 3))
M = np.array([[tp, fn], [fp, tn]])
ax.imshow(M, cmap="Blues")
for (i, j), v in np.ndenumerate(M):
    ax.text(j, i, f"{v:,}", ha="center", va="center",
            color="white" if v > M.max() / 2 else "black")
ax.set_xticks([0, 1], ["Attack", "Normal"]); ax.set_yticks([0, 1], ["Attack", "Normal"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
fig.tight_layout(); fig.savefig(f"{out}/fig_confusion_matrix.png"); plt.close(fig)

# ---- ROC -------------------------------------------------------------------
f, t, _ = roc_curve(y, score)
a = roc_auc_score(y, score)
# operating point must be on/below the curve (tolerance for interpolation)
assert np.interp(fpr, f, t) >= tpr - 1e-3, "operating point above ROC curve!"
fig, ax = plt.subplots(figsize=(3.4, 3))
ax.plot(f, t, label=f"{method} (AUC = {a:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=.8, label="chance")
ax.scatter([fpr], [tpr], c="r", zorder=3, label="operating point")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.legend(loc="lower right"); fig.tight_layout()
fig.savefig(f"{out}/fig_roc.png"); plt.close(fig)

# ---- Precision-Recall (baseline = prevalence, not a sloped line) -----------
p, r, _ = precision_recall_curve(y, score)
ap = average_precision_score(y, score)
assert prec <= 1.0 and (np.max(p[r >= tpr - 1e-3]) + 1e-3 >= prec), \
    "operating point above PR curve!"
fig, ax = plt.subplots(figsize=(3.4, 3))
ax.plot(r, p, label=f"{method} (AP = {ap:.3f})")
ax.axhline(y.mean(), color="k", ls="--", lw=.8,
           label=f"no-skill (prevalence = {y.mean():.2f})")
ax.scatter([tpr], [prec], c="r", zorder=3, label="operating point")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1.02)
ax.legend(loc="lower left"); fig.tight_layout()
fig.savefig(f"{out}/fig_pr_curve.png"); plt.close(fig)

# ---- sensitivity of alpha and tau -----------------------------------------
try:
    g = pd.read_csv(f"{out}/sensitivity_grid_seed0.csv")
    g = g[g.method == ("gated" if method == "hybrid_gated" else "direct")]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for ax, col, ttl in zip(axs, ["test_f1", "test_fpr"], ["F1", "FPR"]):
        pv = g.pivot(index="alpha", columns="tau", values=col)
        im = ax.imshow(pv.values, aspect="auto", origin="lower", cmap="viridis")
        ax.set_xticks(range(0, len(pv.columns), 3), pv.columns[::3])
        ax.set_yticks(range(len(pv.index)), pv.index)
        ax.set_xlabel(r"threshold $\tau$"); ax.set_ylabel(r"$\alpha$")
        ax.set_title(ttl); fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(f"{out}/fig_sensitivity.png"); plt.close(fig)
except FileNotFoundError:
    pass

# ---- leave-one-category-out ------------------------------------------------
try:
    lo = pd.read_csv(f"{out}/loco_runs.csv")
    s = lo.groupby(["held_out", "method"]).detection_rate.mean().unstack()
    s = s[[c for c in ["rf_only", "ae_only", "hybrid_gated",
                       "hybrid_direct_fusion", "hybrid_rescue"] if c in s]]
    s.plot.bar(figsize=(7, 3), width=.8); plt.ylabel("detection rate (unseen category)")
    plt.xticks(rotation=40, ha="right"); plt.tight_layout()
    plt.savefig(f"{out}/fig_loco.png"); plt.close()
except FileNotFoundError:
    pass
print("figures written to", out)
