# Revision pipeline for 9540-JCS (Major Revisions, due 15 Jan 2027)

Everything the editor asked to be *evidenced* is produced by these scripts.
**No number in the paper may be typed in by hand: every table and figure must
come from the files this code writes.** The code was smoke-tested on a small
synthetic file only (`make_synthetic_demo.py`); those outputs are meaningless
and must never be quoted.

## Setup
```
pip install numpy pandas scipy scikit-learn matplotlib joblib pyspark pyarrow
pip install xgboost        # optional; otherwise HistGradientBoosting is used
pip install torch          # only for baseline_transformer.py
```
Put the CSVs of each dataset in a folder. Check `DATASETS` in `common.py`
against YOUR column names (the label column, identifier columns to drop,
categorical columns).

## Run order
```
# 1. Main results, repeated runs, ablations, leave-one-category-out, stats
python run_experiments.py --dataset unsw-nb15 --data "/data/unsw/*.csv" --out results/unsw --seeds 10
python run_experiments.py --dataset cicids2017 --data "/data/cic/*.csv"  --out results/cic  --seeds 10
# (add --max-rows N if memory is limited and STATE the subsampling in the paper)

# 2. Transformer baseline on the same splits (untested, see file header)
python baseline_transformer.py --dataset unsw-nb15 --data "/data/unsw/*.csv" --out results/unsw

# 3. Figures from the saved predictions (stops if a figure would contradict the matrix)
python figures.py results/unsw            # gated hybrid
python figures.py results/unsw hybrid_direct_fusion

# 4. Latency + scalability: one call per cluster size, rows are appended
python spark_scalability.py --model results/unsw/model_seed0.joblib --dataset unsw-nb15 \
   --data "/data/unsw/*.csv" --out results/unsw/scalability.csv \
   --master local[1] --nodes 1 --cores-per-node 1
spark-submit --master spark://HOST:7077 spark_scalability.py ... --nodes 4 --cores-per-node 8 --mem-per-node-gb 32
```
Use identical Spark settings, Python and scikit-learn versions on all workers.

## What each output answers (editor's numbering)

| Editor point | Output | Notes |
|---|---|---|
| 1 raw logs, code | `run.log`, `config.json`, `predictions_seed0.npz`, all CSVs, these scripts | upload as supplementary material / repository |
| 1 per-dataset results, confusion matrices, size, class balance | `main_runs.csv`, `confusion_seed0.csv` (TP/FN/FP/TN, n_test, n_attack, n_normal) | run once per dataset, never pool the two |
| 1 hardware | first lines of `run.log`; fill cluster facts in the paper | nodes, cores, RAM per node |
| 1 latency definition, why hybrid vs RF | `scalability.csv` columns `single_record_ms`, `per_record_ms`, `batch_p50/p95_ms`; `cost.csv` `frac_forwarded_to_ae` | the gated hybrid cannot be faster than RF alone on the same cluster; if your old Table 5 said so, the old baselines were run differently |
| 1 node scalability | `scalability.csv` over `nodes` / `total_cores` | include the 1-node row |
| 2 zero-day | `loco_runs.csv`, `loco_summary.csv`, `fig_loco.png` | compares RF, AE, gated, direct fusion, and `hybrid_rescue` |
| 2 "RF says normal so AE never sees it" | `hybrid_rescue` vs `hybrid_gated` in LOCO | the gated rule can only remove detections |
| 3 SOTA, same splits | `main_summary.csv` (RF, AE, XGBoost/HGB, MLP, Isolation Forest) + `transformer_runs.csv` | cite the real papers you compare with |
| 3 two-stage vs direct fusion | `hybrid_gated` vs `hybrid_direct_fusion` | |
| 3 mean ± SD and significance | `main_summary.csv`, `significance.csv` (Wilcoxon, paired t over seeds; exact McNemar on seed 0) | use >= 10 seeds, Wilcoxon cannot reach p<0.05 with fewer than 6 |
| 4 separate ablations, all metrics | `ablation_summary.csv` (none, each alone, full, full minus each) | |
| 4 τ, α, sensitivity | `selected_params.csv`, `sensitivity_grid_seed0.csv`, `fig_sensitivity.png` | selection uses validation only; the grid also shows test for transparency |
| 4 training time, CPU, memory | `cost.csv` (`train_*_s`, `infer_*_s`, `peak_mem_mb`) | cluster CPU/memory from the Spark UI or `top` |
| 4 cross-dataset | see "Cross-dataset" below | not automated |

## Definitions fixed in code (state them in the paper)
* **Entropy filter** = keep the k features with the highest mutual information
  (information gain) with the label; k defaults to half the features.
* **Behavioural profiling** = per-flow deviation from the benign profile of
  the 10 most informative features (mean |z|, max |z|, share |z|>3). It needs
  no user or IP identifiers. If your earlier results used another definition,
  change `FeatureBuilder` and say so.
* **Normalisation of E_AE**: min-max over validation errors, clipped to [0,1]
  (as in the paper); `--norm robust` uses the 0.5 / 99.5 percentiles instead.
* **Decision rules**: `hybrid_gated` = paper's Algorithm 1 (AE only for RF
  attack candidates); `hybrid_direct_fusion` = score S on every record;
  `hybrid_rescue` = gated rule plus AE alone may flag RF-normal records.
  α in {0.3,...,0.9}, τ in {0.05,...,0.95} and the AE-only threshold are chosen
  on the validation split to maximise F1 (ties: lower FPR).
* **Splits**: stratified 70/15/15 by category, re-drawn per seed; exact
  duplicate flows are removed first to avoid leakage between splits; the
  counts before/after are in `run.log`.
* **LOCO**: the held-out category is removed from RF training AND from
  validation (so thresholds do not see it) and from the feature-selection
  labels; it stays in the test split.

## Cross-dataset (editor point 4)
UNSW-NB15 and CICIDS2017 have different features, so train-on-A/test-on-B
needs a shared feature set (e.g. duration, forward/backward packets and bytes,
packet and byte rates, mean inter-arrival times, with units converted).
Build one CSV per dataset with those common columns, then run
`run_experiments.py` with models trained on one and evaluated on the other.
This part is deliberately left to you because the mapping must be justified
in the paper. If it cannot be done, say so in the response letter and narrow
the generalisation claim, as the editor allows.

## Known limits of this package
* Tested only on synthetic data, with scikit-learn, in Spark local mode.
* The autoencoder is a scikit-learn `MLPRegressor` (128-32-128, Adam, lr 0.001,
  batch 64, up to 100 epochs, early stopping). If the paper says PyTorch or
  Keras, either say scikit-learn or swap `fit_rf_ae`.
* `baseline_transformer.py` is untested (no torch in the test environment).
* Volume scaling in `spark_scalability.py` replicates records; it measures
  throughput only. Say so in the paper.
