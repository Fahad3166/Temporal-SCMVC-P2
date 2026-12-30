# PAMAP2 controlled baselines

All 15 runs passed the local checks. The [per-seed scores](results.csv) are rounded to four decimals. The [Overleaf table and discussion](pamap2_controlled.tex) and paired differences use the summaries computed from unrounded local records. Averaging the CSV can change the last decimal.

## Protocol and checks

The [controlled protocol](../controlled_baselines.md) used the baseline heart-rate preprocessing, four views (1, 17, 17 and 17 channels), 50 steps and stride 25. For each seed, all three encoders shared a random sample of 5,000 windows from 77,506. Each draw contained nine participants and twelve classes. Training used batches of 64, 30 pretraining epochs and 50 joint epochs. Scores come from joint epoch 50.

The runner on p2/seed-thread-controls at a2dee85 accepts one seed at a time. From the repository root, an example command is

```sh
python temporal_scmvc/run_baselines.py full --dataset pamap2 --seed 42 --threads 1
```

Repeat separately for seeds 43–46. The local verification checked settings, file presence, finite scores, final epoch, subject and class counts, and byte equality of the index archives within each seed. The models share an archive through links. This check confirms the same archive was available to each model. The interrupted seed 43 MLP attempt was excluded. Only its completed rerun contributes scores and runtime.

## Paired differences

Each entry gives the first model minus the second, with sample SD across the five paired draws and strict wins for the first model.

| Difference | ACC | NMI | ARI | Purity |
|---|---|---|---|---|
| TCN − MLP | −0.0628 ± 0.0278 (0/5) | −0.0683 ± 0.0136 (0/5) | −0.0482 ± 0.0169 (0/5) | −0.0790 ± 0.0228 (0/5) |
| LSTM − MLP | −0.0577 ± 0.0168 (0/5) | −0.0560 ± 0.0119 (0/5) | −0.0376 ± 0.0140 (0/5) | −0.0615 ± 0.0219 (0/5) |
| LSTM − TCN | +0.0050 ± 0.0333 (3/5) | +0.0123 ± 0.0201 (4/5) | +0.0105 ± 0.0217 (4/5) | +0.0175 ± 0.0278 (4/5) |

## Runtime and interpretation

The 15 completed runs took 16.81 hours on an M4 MacBook Air with one PyTorch CPU thread. Totals across five seeds were 0.37 hours for MLP, 15.11 for TCN and 1.33 for LSTM. These are hardware-specific run times.

The MLP led every paired comparison against both temporal encoders on all four metrics. Seeds vary the sampled windows, initialization and clustering together. The same participants appear across draws and some windows overlap. The results describe transductive clustering. Isolating the effect of pooling requires a separate experiment.
