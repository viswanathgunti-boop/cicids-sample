#!/usr/bin/env python3
"""Transformer baseline (editor point 3) on the SAME splits/features.

NOT TESTED by the author of this file: torch could not be installed in the
sandbox where the rest of the pipeline was tested.  Run it on a smoke-test
subset first (--max-rows 20000 --epochs 2).  It is a feature-tokenizer
Transformer encoder (FT-Transformer style) for tabular flow records, a
standard tabular counterpart of the Transformer IDS models cited in the
literature.  Cite the specific Transformer-based IDS papers you compare with,
and say that this is a re-implementation, not their code, unless it is.
Appends rows to <out>/transformer_runs.csv in the same format as main_runs.csv.
"""
import argparse, os
import numpy as np, pandas as pd, torch, torch.nn as nn
import common as C

class FTT(nn.Module):
    def __init__(s, d_in, d=32, heads=4, layers=2):
        super().__init__()
        s.w = nn.Parameter(torch.randn(d_in, d) * .02); s.b = nn.Parameter(torch.zeros(d_in, d))
        s.cls = nn.Parameter(torch.zeros(1, 1, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4*d, .1, batch_first=True), layers)
        s.head = nn.Linear(d, 1)
    def forward(s, x):
        t = x.unsqueeze(-1) * s.w + s.b
        t = torch.cat([s.cls.expand(len(x), -1, -1), t], 1)
        return s.head(s.enc(t)[:, 0]).squeeze(-1)

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--max-rows", type=int)
ap.add_argument("--pca-var", type=float, default=0.95)
a = ap.parse_args()
X, y, cat = C.load_dataset(a.dataset, a.data, a.max_rows)
rows = []
for seed in range(a.seeds):
    torch.manual_seed(seed)
    tr, va, te = C.split(y, cat, seed)
    # transformer works on scaled features; no PCA (tokens = features)
    fb = C.FeatureBuilder(C.DATASETS[a.dataset]["categorical"], seed=seed)
    Z = lambda i: torch.tensor(fb.transform(X.iloc[i]), dtype=torch.float32)
    Ztr = torch.tensor(fb.fit_transform(X.iloc[tr], y[tr]), dtype=torch.float32)
    Zva, Zte = Z(va), Z(te)
    ytr = torch.tensor(y[tr], dtype=torch.float32)
    m = FTT(Ztr.shape[1]); opt = torch.optim.AdamW(m.parameters(), 1e-3)
    best, best_state = -1, None
    for ep in range(a.epochs):
        m.train(); perm = torch.randperm(len(Ztr))
        for i in range(0, len(perm), 256):
            ix = perm[i:i+256]; opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(m(Ztr[ix]), ytr[ix]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): pv = (m(Zva) > 0).numpy().astype(int)
        f1 = C.metrics(y[va], pv)["f1"]
        if f1 > best: best, best_state = f1, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad(): s = torch.sigmoid(m(Zte)).numpy()
    r = dict(seed=seed, method="transformer_ftt"); r.update(C.metrics(y[te], (s >= .5).astype(int), s)); rows.append(r)
os.makedirs(a.out, exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(a.out, "transformer_runs.csv"), index=False)
