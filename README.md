# Temporal SCMVC for wearable activity clustering

This P2 project compares MLP, TCN and LSTM encoders in SCMVC. It then asks whether signal summaries improve clustering of frozen LSTM embeddings. The decoders, common projection and fusion layers share the same design across the baseline runs. Encoder parameter counts differ.

## Check the results without training

From the repository root, run these two commands with Python 3.9. They use the standard library and require no datasets or checkpoints.

```bash
python docs/experiments/fusion/verify_pairs.py
python temporal_scmvc/run_baselines.py plan --dataset mhealth --seed 42 --threads 1
```

The first command checks the [20 paired scores](docs/experiments/fusion/P2_paired_fusion.csv) and reports the mean, sample SD and win count for each metric. The second prints a three-model schedule. Omit the plan flags to list all 60 baseline runs.

## Results across five seeds

Each cell under an encoder is mean final-epoch clustering accuracy (ACC). The last column gives the mean paired change from LSTM to equal fusion in percentage points. Links lead to the baseline records.

| Dataset | MLP | TCN | LSTM | Equal fusion | ACC change |
|---|---:|---:|---:|---:|---:|
| [HAR](docs/experiments/har/) | 0.4920 | 0.5222 | 0.6630 | 0.7248 | +6.18 |
| [MHEALTH](docs/experiments/mhealth/) | 0.4744 | 0.4622 | 0.5744 | 0.6019 | +2.74 |
| [PAMAP2](docs/experiments/pamap2/) | 0.4933 | 0.4306 | 0.4356 | 0.4619 | +2.63 |
| [WISDM](docs/experiments/wisdm/) | 0.3726 | 0.4148 | 0.3600 | 0.4116 | +5.16 |

Equal fusion improved ACC, NMI and ARI in 20 of 20 comparisons with LSTM. Purity improved in 19. Mean ACC rose by 4.18 percentage points. Signal summaries alone achieved higher mean ACC than equal fusion on MHEALTH and PAMAP2. TCN led on WISDM and accounted for 42.02 of the 47.26 baseline training hours there.

The results describe clustering of sampled windows. The five seeds can share windows and participants. They do not measure performance on unseen people. Benchmark preparation uses annotations and the known class count sets the number of clusters. Training and the equal-weight combination use no per-window activity targets. We report the last joint epoch and use reference labels for external scoring.

## Reproduce the experiments

Use a Git checkout on a system supporting directory symlinks. The timing and training commands record the Git revision via `git rev-parse HEAD`. A source ZIP supports the two checks above but lacks Git history. For a fresh checkout of the review branch, run

```bash
git clone --branch p2/submission-review https://github.com/Fahad3166/Temporal-SCMVC-P2.git
cd Temporal-SCMVC-P2
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-p2.txt
python -m pip check
python temporal_scmvc/check_adaptive_fusion.py
```

The controlled runs used Python 3.9.25 on CPU. [P2 dependencies](requirements-p2.txt) cover the controlled and fusion commands. The broader requirements.txt remains available for earlier scripts. The engine uses CUDA when available. On a CUDA host, run `export CUDA_VISIBLE_DEVICES=""` before training to request the CPU path.

## Datasets

Datasets are **not** included. Download HAR, WISDM, PAMAP2, MHEALTH from the UCI repository and extract them under the repository root. The loaders expect these paths.

    HAR_dataset/UCI HAR Dataset/
    data/MHEALTHDATASET/
    data/pamap2+physical+activity+monitoring/PAMAP2_Dataset/Protocol/
    data/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset/wisdm-dataset/


WISDM uses a 20-file limit per view. Its phone and watch accelerometer and gyroscope directories belong under `wisdm-dataset/raw/`. A separate Git worktree needs its own access to the data and any saved checkpoints.

## Train one seed

Use one dataset from `har`, `mhealth`, `pamap2` or `wisdm` and one seed from 42 through 46. The timing command is optional. Full training can take hours.

```bash
python temporal_scmvc/run_baselines.py time --dataset mhealth --seed 42 --threads 1
python temporal_scmvc/run_baselines.py full --dataset mhealth --seed 42 --threads 1
```

The timing check runs one reconstruction and one joint epoch per model. The full command runs MLP, TCN and LSTM sequentially with 5,000 shared windows, batch size 64, 30 reconstruction epochs and 50 joint epochs. Repeat separately for each seed. Keep the revision and environment fixed during each series. The archived HAR runs used revision `7727932`, which processed all five seeds together.

Under `p2_results/controlled_v1/`, timing outputs go to `time/threads_1/`. Full runs use `full/<dataset>/<seed>/<model>/`. Each model has a run log, evaluation history, checkpoint and completion record. Its indices link to the shared seed directory. Inspect the log before retrying an interrupted run. The runner preserves incomplete runs and rejects changes in identity. Use a fresh checkout for a new series.

## Replay fusion on saved checkpoints

From the same repository root, after full training, run

```bash
python temporal_scmvc/adaptive_fusion.py --source full --dataset mhealth --seed 42
```

This command expects the original data and completed MLP and LSTM outputs under the default full-run path with one PyTorch thread. It checks sampled indices and compares both replayed baselines with their saved scores. See the [WISDM seed 46 replay note](docs/experiments/wisdm/README.md).

Read the row with **alpha = 0.5** for equal fusion, regardless of the selected column. Each view contributes standardized channel means, standard deviations and root mean square changes at three lags. The script combines normalized signal features with the normalized frozen LSTM embedding before K-means. Alpha weights the LSTM contribution to squared distance. Zero uses signals alone and one uses LSTM alone. The selected flag identifies a separate five-split stability experiment.

## Supporting material

- [Training protocol](docs/experiments/controlled_baselines.md) and [model sizes](docs/experiments/baseline_models.csv)
- [Data and evaluation audit](docs/P2_DATA_AUDIT.md)
- [Signal summaries](docs/experiments/signal_fusion.md) and [stability selection](docs/experiments/adaptive_fusion.md)
- [Separate PAMAP2 preprocessing study](docs/experiments/PAMAP2_Experiment_B_Protocol.md)

## Earlier work

The [P1 comparison](P1_CONTROLLED_RESULTS.md), P1 report, `p1_results/`, `logs_har_full.txt` and HAR logs under `p2_results/full_runs/` provide historical context. The archived indices for seeds 0–2 belong to earlier runs. For the P2 comparison use seeds 42–46 and the linked tables above. The controlled runner imports the original root-level `network.py`, so keep the repository layout intact.
