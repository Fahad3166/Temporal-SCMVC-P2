# Temporal SCMVC

How does the encoder affect multi-view clustering of wearable sensor data? We compare a flattened MLP, a temporal convolutional network (TCN) and an LSTM while keeping the SCMVC decoders, common projection and fusion layers fixed. Encoder parameter counts differ.

## HAR results

All 15 HAR runs are complete. For each seed (42–46), the models shared 5,000 windows sampled uniformly without replacement from 7,352 training windows. We report the final joint epoch after 30 reconstruction and 50 joint epochs. Each entry is the mean ± sample standard deviation over five seeds.

| Encoder | ACC | NMI | ARI | Purity |
|---|---:|---:|---:|---:|
| MLP | 0.4920 ± 0.0376 | 0.4207 ± 0.0415 | 0.3573 ± 0.0212 | 0.5155 ± 0.0227 |
| TCN | 0.5222 ± 0.0319 | 0.4876 ± 0.0191 | 0.3316 ± 0.0348 | 0.5240 ± 0.0306 |
| LSTM | 0.6630 ± 0.0584 | 0.6287 ± 0.0588 | 0.4985 ± 0.0738 | 0.6662 ± 0.0610 |

The LSTM led on all four metrics in every seed. The TCN improved NMI over the MLP in every seed but had lower ARI in four. These scores describe clustering of the training windows. Performance on unseen participants and the benefit of adaptive routing remain open questions.

- [HAR scores and paired differences](docs/experiments/har/)
- [Controlled baseline protocol](docs/experiments/controlled_baselines.md) and [model sizes](docs/experiments/baseline_models.csv)
- [Data and evaluation audit](docs/P2_DATA_AUDIT.md)
- [Separate PAMAP2 preprocessing study](docs/experiments/PAMAP2_Experiment_B_Protocol.md)

The remaining controlled comparisons cover MHEALTH, PAMAP2 and WISDM. Earlier best-epoch results and the stratified PAMAP2 study are excluded from this table.

## Datasets

Datasets are **not** included. Download HAR, WISDM, PAMAP2, MHEALTH from the UCI repository and place them at:

    HAR_dataset/UCI HAR Dataset/
    data/MHEALTHDATASET/
    data/pamap2+physical+activity+monitoring/PAMAP2_Dataset/Protocol/
    data/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset/wisdm-dataset/

## Reproduce the HAR comparison

Use training revision `7727932` for the archived runs. The CPU environment used Python 3.9.25, PyTorch 2.8.0, NumPy 2.0.1 and scikit-learn 1.6.1. From the repository root in the configured environment, inspect the plan and run HAR with a fresh output directory.

```bash
python temporal_scmvc/run_baselines.py plan --dataset har
python temporal_scmvc/run_baselines.py full --dataset har --root p2_results/har_reproduction
```

The full command runs all five seeds sequentially. Within each seed, the models share a sampling archive. The runner writes a log, score history, final checkpoint and completion record per model. Keep the same code revision and settings when resuming. Use a new output root if either changes.
