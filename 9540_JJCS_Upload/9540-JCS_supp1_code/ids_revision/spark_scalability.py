#!/usr/bin/env python3
"""Latency, throughput and node-scalability measurements (editor point 1).

Per-record latency is defined here in three explicit ways:
  * single_record_ms  : median time to classify ONE record, online, no Spark
  * per_record_ms     : wall-clock / number of records for a full Spark job
  * batch_p50/p95_ms  : time one micro-batch spends in the model code
                        (preprocessing + inference, excl. Spark serialisation)

All methods (RF only, AE only, gated hybrid, direct fusion) run through the
SAME code path on the SAME cluster, so numbers are comparable.  The gated
hybrid really skips the autoencoder for records the RF calls normal.

Run once per cluster size, e.g.
  spark-submit --master local[1] spark_scalability.py ... --nodes 1 --cores-per-node 1
  spark-submit --master spark://HOST:7077 ... --nodes 4 --cores-per-node 8
Rows are APPENDED to --out, so the file collects the whole scaling study.

Volume scaling replicates the cleaned records (cross join with a counter);
say so in the paper -- it measures throughput, not detection quality.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import time

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ["rf_only", "ae_only", "hybrid_gated", "hybrid_direct_fusion"]
_B = {}


def _bundle(path):
    if path not in _B:
        _B[path] = joblib.load(path)
    return _B[path]


def infer(pdf: pd.DataFrame, b: dict, method: str) -> np.ndarray:
    """Preprocess + classify a pandas batch with the chosen method."""
    from models import gated, direct, recon_error
    Z = b["fb"].transform(pdf)
    lo, hi = b["lo"], b["hi"]
    norm = lambda e: np.clip((e - lo) / max(hi - lo, 1e-12), 0, 1)
    if method == "rf_only":
        return (b["rf"].predict_proba(Z)[:, 1] >= 0.5).astype(int)
    if method == "ae_only":
        return (norm(recon_error(b["ae"], Z)) >= b["params"]["ae_theta"]).astype(int)
    p = b["rf"].predict_proba(Z)[:, 1]
    a, t = b["params"]["gated" if method == "hybrid_gated" else "direct"]
    if method == "hybrid_direct_fusion":
        return direct(p, norm(recon_error(b["ae"], Z)), a, t)[0]
    cand = p >= 0.5                      # gated: AE only on candidates
    en = np.zeros_like(p)
    if cand.any():
        en[cand] = norm(recon_error(b["ae"], Z[cand]))
    return gated(p, en, a, t)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model_seed0.joblib")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="csv, rows are appended")
    ap.add_argument("--volumes-gb", type=float, nargs="+", default=[1, 5, 10, 20])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--master", default=None)
    ap.add_argument("--nodes", type=int, required=True)
    ap.add_argument("--cores-per-node", type=int, required=True)
    ap.add_argument("--mem-per-node-gb", type=float, default=float("nan"))
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--batch-records", type=int, default=5000)
    args = ap.parse_args()

    import common as C
    from pyspark import SparkFiles
    from pyspark.sql import SparkSession, functions as F

    b = joblib.load(args.model)
    X, y, cat = C.load_dataset(args.dataset, args.data)
    files = sorted(glob.glob(args.data))
    raw_bytes = sum(os.path.getsize(f) for f in files)
    bytes_per_rec = raw_bytes / len(X)

    # ---- single-record (online) latency, no Spark ----
    single = {}
    for m in args.methods:
        ts = []
        for i in range(300):
            row = X.iloc[[i % len(X)]]
            t = time.perf_counter(); infer(row, b, m)
            ts.append((time.perf_counter() - t) * 1e3)
        single[m] = float(np.median(ts[20:]))

    spark = SparkSession.builder.appName("ids-scalability")
    if args.master:
        spark = spark.master(args.master)
    spark = spark.getOrCreate()
    sc = spark.sparkContext
    for f in ("common.py", "models.py"):
        sc.addPyFile(os.path.join(HERE, f))
    sc.addFile(args.model)
    mname = os.path.basename(args.model)
    total_cores = args.nodes * args.cores_per_node
    cols = list(X.columns)
    bsz = args.batch_records

    base = spark.createDataFrame(X).cache()
    base.count()

    def make_fn(method):
        # No Arrow / pandas-UDF needed: rows are turned into pandas batches
        # inside the executor.  One tuple per batch is returned:
        # (records, predicted attacks, model seconds for the batch).
        def fn(rows):
            bb = _bundle(SparkFiles.get(mname))
            buf = []

            def flush():
                pdf = pd.DataFrame(buf, columns=cols)
                t = time.perf_counter()
                pred = infer(pdf, bb, method)
                return (len(buf), int(pred.sum()),
                        (time.perf_counter() - t) * 1e3)
            for r in rows:
                buf.append(tuple(r))
                if len(buf) == bsz:
                    yield flush(); buf = []
            if buf:
                yield flush()
        return fn

    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["nodes", "cores_per_node", "total_cores",
                        "mem_per_node_gb", "volume_gb_target", "n_records",
                        "method", "repeat", "wall_s", "records_per_s",
                        "per_record_ms", "batch_p50_ms", "batch_p95_ms",
                        "single_record_ms"])
        for vol in args.volumes_gb:
            reps = max(1, int(round(vol * 1024 ** 3 / bytes_per_rec / len(X))))
            big = (base.crossJoin(spark.range(reps).withColumnRenamed("id", "_rep"))
                   .drop("_rep").repartition(total_cores * 4)).cache()
            n = big.count()
            for m in args.methods:
                # one untimed warm-up pass (JIT, model load, cache) so the
                # first method is not penalised
                big.rdd.mapPartitions(make_fn(m)).collect()
                for r in range(args.repeats):
                    t = time.perf_counter()
                    stats = big.rdd.mapPartitions(make_fn(m)).collect()
                    wall = time.perf_counter() - t
                    ms = np.array([x[2] for x in stats])
                    w.writerow([args.nodes, args.cores_per_node, total_cores,
                                args.mem_per_node_gb, vol, n, m, r,
                                round(wall, 3), round(n / wall, 1),
                                round(wall / n * 1e3, 5),
                                round(float(np.percentile(ms, 50)), 2),
                                round(float(np.percentile(ms, 95)), 2),
                                round(single[m], 3)])
                    fh.flush()
            big.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
