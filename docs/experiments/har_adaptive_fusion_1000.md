# HAR stability selection pilot

The [15 candidate rows](har_adaptive_fusion_1000.csv) follow the [selection protocol](adaptive_fusion.md) at 53efaa8. Each Mac run used 1,000 sampled HAR training windows and frozen pilot checkpoints after 10 reconstruction and 15 joint epochs. Both baseline replays matched for each seed. The nine rows at alpha 0, 0.5 and 1 reproduced the [fixed controls](har_signal_fusion_1000.csv). All reported mean stability values agree with the five split scores and selection maximized mean stability in each run.

| Seed | Selected LSTM weight | Mean stability | Selected ACC | Equal fusion ACC | Extraction and selection (s) |
|---|---|---|---|---|---|
| 42 | 1 | 0.8644 | 0.565 | 0.572 | 1.87 |
| 43 | 1 | 0.8425 | 0.665 | 0.672 | 1.78 |
| 44 | 0.5 | 0.8426 | 0.548 | 0.548 | 1.84 |

## Mean and sample SD across three seeds

| LSTM weight | ACC | NMI | ARI | Purity |
|---|---|---|---|---|
| 0 | 0.5570 ± 0.0255 | 0.6039 ± 0.0101 | 0.5056 ± 0.0217 | 0.6117 ± 0.0086 |
| 0.25 | 0.5547 ± 0.0159 | 0.5980 ± 0.0070 | 0.4990 ± 0.0181 | 0.6043 ± 0.0189 |
| 0.5 | 0.5973 ± 0.0658 | 0.5910 ± 0.0354 | 0.4822 ± 0.0439 | 0.6193 ± 0.0647 |
| 0.75 | 0.5787 ± 0.0747 | 0.5806 ± 0.0297 | 0.4704 ± 0.0347 | 0.6050 ± 0.0616 |
| 1 | 0.5800 ± 0.0786 | 0.5785 ± 0.0380 | 0.4726 ± 0.0447 | 0.6053 ± 0.0690 |
| Adaptive | 0.5927 ± 0.0632 | 0.5867 ± 0.0377 | 0.4789 ± 0.0445 | 0.6143 ± 0.0628 |

## Adaptive minus fixed

Entries give the mean and sample SD of within-seed differences before rounding, followed by wins/ties/losses for the selector.

| Fixed weight | ACC | NMI | ARI | Purity |
|---|---|---|---|---|
| 0 | 0.0357 ± 0.0598 (2/0/1) | -0.0172 ± 0.0370 (2/0/1) | -0.0268 ± 0.0571 (2/0/1) | 0.0027 ± 0.0666 (1/0/2) |
| 0.25 | 0.0380 ± 0.0720 (2/0/1) | -0.0113 ± 0.0447 (1/0/2) | -0.0202 ± 0.0598 (2/0/1) | 0.0100 ± 0.0753 (2/0/1) |
| 0.5 | -0.0047 ± 0.0040 (0/1/2) | -0.0043 ± 0.0042 (0/1/2) | -0.0034 ± 0.0029 (0/1/2) | -0.0050 ± 0.0044 (0/1/2) |
| 0.75 | 0.0140 ± 0.0249 (2/0/1) | 0.0061 ± 0.0094 (2/0/1) | 0.0084 ± 0.0104 (2/0/1) | 0.0093 ± 0.0175 (2/0/1) |
| 1 | 0.0127 ± 0.0219 (1/2/0) | 0.0082 ± 0.0142 (1/2/0) | 0.0062 ± 0.0108 (1/2/0) | 0.0090 ± 0.0156 (1/2/0) |

## Interpretation

All gains over LSTM alone came from selecting equal fusion on seed 44. That choice led ACC and ARI for this seed, while alpha 0.25 led NMI and signals alone led purity. On seed 43 equal fusion had the lowest stability and led all four external scores. The selector never beat equal fusion on any metric.

These three transductive draws give no evidence of an advantage over equal fusion. Keep the original rule for the separate 5,000-window evaluation. Sample size and training duration both change. Keep WISDM fusion scores unseen during method development.
