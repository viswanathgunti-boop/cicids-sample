# Cluster run for editor point 1 (scalability over worker nodes)

I could not run this: the workspace has one 2-vCPU machine. This guide lets you do it on
any Spark standalone or YARN cluster with 2 or more worker nodes. About 1-2 hours.

## What the editor asked
"Report scalability across different numbers of worker nodes, with a single-node baseline."
So you need rows for 1 node (baseline), then 2 nodes, then 4 nodes if you have them,
with the same data volume, the same model, the same Spark settings.

## 1. Prepare every machine (driver and workers)
Same Python (3.10 or newer), same package versions on all machines:

    pip install numpy pandas scipy scikit-learn==1.9.1 joblib pyspark==3.5.3 pyarrow

(Use the scikit-learn version printed in your results `run.log` if it differs. The joblib
model must be loaded with the version that saved it.)
Java 11 or 17 must be installed on every node. Copy the `ids_revision` folder to the same
path on every node, or to a shared folder.

## 2. Get the model file
Either copy `model_seed0.joblib` from a results folder, or re-create it in about 2 minutes:

    python run_experiments.py --dataset unsw-nb15 --data "/data/unsw/*.csv" \
        --out results/unsw_model --seeds 1 --skip ablation loco --no-baselines

(`model_seed0.joblib` is then in `results/unsw_model/`.)

## 3. Put the data where every worker can read it
UNSW-NB15 train and test CSV files on a shared path (NFS, HDFS or the same local path on
every node).

## 4. Run: one call per cluster size, rows are appended to one CSV
Single-node baseline (one worker, one core, then all cores of that node):

    spark-submit --master spark://HOST:7077 --total-executor-cores 1 \
        spark_scalability.py --model results/unsw_model/model_seed0.joblib \
        --dataset unsw-nb15 --data "/data/unsw/*.csv" --out results/unsw/scalability_cluster.csv \
        --nodes 1 --cores-per-node 1 --mem-per-node-gb 16

For N nodes with C cores each (repeat for N = 1, 2, 4):

    spark-submit --master spark://HOST:7077 --total-executor-cores $((N*C)) \
        --executor-memory 12g spark_scalability.py \
        --model results/unsw_model/model_seed0.joblib --dataset unsw-nb15 \
        --data "/data/unsw/*.csv" --out results/unsw/scalability_cluster.csv \
        --nodes N --cores-per-node C --mem-per-node-gb 16 --repeats 3

Rules for a fair test:
* Same `--volumes-gb`, `--repeats` and `--batch-records` in every call.
* Do not run other jobs on the cluster during the test.
* Note the exact machine type: vCPUs and RAM per node, network (for the manuscript).
* For YARN, use `--master yarn` and give the same `--num-executors` and `--executor-cores`.

## 5. Record CPU and memory
From the Spark UI (port 4040 on the driver) record executor peak memory and CPU time for
each run, or run `top` or `sar` on the workers. Report these in Table 8 or a new table.

## 6. Send me or paste into the manuscript
Send `scalability_cluster.csv` and the machine description. I will add a table of
records/s against number of nodes, the speed-up over the single-node baseline
(speed-up = records/s on N nodes divided by records/s on 1 node), and update section 5.6,
the limitations, and the response letter row 1e.

## What to expect and how to report it honestly
* The hybrid runs the RF on every record and the autoencoder on about 62-64% of them, so
  it should not be faster than the RF alone at any cluster size.
* Speed-up is rarely linear. Report what you measure, even if it is far below N times.
* If a larger cluster is slower at the small volume, say so: scheduling overhead dominates.
* Volume scaling replicates records; it measures throughput, not new-data accuracy.

## Manuscript text to use once you have numbers
"Table X. Throughput (records/s) of each method on 1, 2 and 4 worker nodes (each node: [vCPUs],
[RAM] GB, [network]), UNSW-NB15 replicated to [volume] records, mean of 3 repeats. The speed-up
of the two-stage hybrid from 1 to 4 nodes was [value] times against an ideal of 4."
