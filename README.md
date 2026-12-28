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

## Run one seed

The archived HAR runs used revision `7727932` with one PyTorch CPU thread. That runner processed all five seeds. The current runner requires a dataset and seed for full training. It runs MLP, TCN and LSTM in sequence, then exits. The default thread count is one.

From the repository root, preview a single seed without starting training.

```bash
python temporal_scmvc/run_baselines.py plan --dataset mhealth --seed 42 --threads 1
```

For a timing check, use `time` in place of `plan`. This measures one reconstruction epoch and one joint epoch on 5,000 windows. Test 1, 2 and 4 threads separately. Timing results go under `time/threads_<count>/<dataset>/<seed>/<model>`. Use a fresh `--root` for repeat measurements because completed runs are reused. Compare durations and check repeatability before fixing a thread count. Short runs alone cannot establish equivalence over the full training budget.

For the 30 + 50 epoch schedule, use `full` in place of `plan`. Keep the same thread count for all three models and all seeds within a dataset. Run each seed from 42 through 46 separately. Use the same revision, data and settings throughout. The default root is `p2_results/controlled_v1`. Each seed has a shared index directory. Model directories contain the log, history, checkpoint and completion record. The runner refuses to overwrite incomplete or mismatched runs.
