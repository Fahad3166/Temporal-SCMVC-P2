# HAR controlled baselines

Training revision `7727932` on CPU with one PyTorch thread. Run from the repository root at that revision with `python temporal_scmvc/run_baselines.py full --dataset har`. Use a fresh output root for an independent rerun. See the [baseline protocol](../controlled_baselines.md) and [parameter counts](../baseline_models.csv).

All 15 runs passed the local checks. The three encoders shared the same 5,000 randomly sampled training windows within each seed, covering 21 subjects and six classes. The checks compared the indices to a fresh seeded draw, checked for nonempty output files and matched the final scores to row 50 of each joint training history.

[Per-seed scores](results.csv) are rounded to four decimals. The [paper table](har_controlled.tex) and paired summaries below use the reported statistics computed from unrounded local scores. Recomputing from the CSV can change the last decimal. The raw checkpoints, histories and index archives remain local.

## Paired differences

Each cell gives the mean difference, sample SD and number of seeds with a strictly higher score for the first encoder. All five seeds are included.

| Difference | ACC | NMI | ARI | Purity |
|---|---|---|---|---|
| TCN − MLP | +0.0302 ± 0.0575 (3/5) | +0.0669 ± 0.0501 (5/5) | −0.0257 ± 0.0408 (1/5) | +0.0084 ± 0.0445 (3/5) |
| LSTM − MLP | +0.1710 ± 0.0533 (5/5) | +0.2080 ± 0.0631 (5/5) | +0.1413 ± 0.0635 (5/5) | +0.1507 ± 0.0524 (5/5) |
| LSTM − TCN | +0.1408 ± 0.0670 (5/5) | +0.1411 ± 0.0642 (5/5) | +0.1670 ± 0.0869 (5/5) | +0.1422 ± 0.0692 (5/5) |

Seeds vary sampling, initialization and clustering together. Windows overlap within the training pool and samples can overlap across seeds. These comparisons describe variation across runs on HAR. They do not evaluate unseen subjects.
