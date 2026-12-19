#!/usr/bin/env python3
"""Make a small, upload-sized CICIDS2017 sample on YOUR computer.

Usage:  python sample_cicids.py "C:/data/MachineLearningCVE/*.csv" cicids_sample.csv [cap_benign cap_attack]
Smaller sample for the 25 MB GitHub browser limit:  ... cicids_sample.csv 20000 4000
Needs only pandas.  Two passes over the daily CSVs, reading in chunks, so it
works on a laptop.  Every flow of a rare class is kept; large classes are
capped (default 40,000 benign, 10,000 per attack class), giving roughly 100-150k rows.
The sample therefore has an artificial class balance: STATE THIS in the paper.
"""
import glob, sys, numpy as np, pandas as pd

pattern, out = sys.argv[1], sys.argv[2]
CAP_BENIGN = int(sys.argv[3]) if len(sys.argv) > 3 else 40000
CAP_ATTACK = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
files = sorted(glob.glob(pattern))
assert files, f"no files match {pattern}"
lab = lambda df: df["Label"].astype(str).str.strip()

counts = pd.Series(dtype=np.int64)
for f in files:                                   # pass 1: class counts
    for ch in pd.read_csv(f, usecols=lambda c: c.strip() == "Label",
                          encoding="latin1", chunksize=500000):
        ch.columns = ["Label"]
        counts = counts.add(lab(ch).value_counts(), fill_value=0)
counts = counts.astype(int)
print(counts.to_string())
cap = {k: (CAP_BENIGN if k.upper() == "BENIGN" else CAP_ATTACK) for k in counts.index}
p = {k: min(1.0, cap[k] / counts[k]) for k in counts.index}

rng = np.random.default_rng(0)
parts = []
for f in files:                                   # pass 2: sample
    for ch in pd.read_csv(f, encoding="latin1", chunksize=200000, low_memory=False):
        ch.columns = [c.strip() for c in ch.columns]
        pr = lab(ch).map(p).to_numpy()
        parts.append(ch[rng.random(len(ch)) < pr])
df = pd.concat(parts, ignore_index=True)
df.to_csv(out, index=False)
print(df.shape); print(lab(df).value_counts().to_string())
