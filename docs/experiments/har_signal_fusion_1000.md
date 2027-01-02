# HAR signal fusion pilot

The [15 score rows](har_signal_fusion_1000.csv) come from the three Mac terminal runs using the [fixed protocol](signal_fusion.md) at 24607c4. Both baseline replays matched on each seed. Each comparison used 1,000 HAR training windows and the original pilot checkpoints after 10 reconstruction and 15 joint epochs. The signal-only control uses no checkpoint. Feature extraction and clustering took 2.05, 1.85 and 2.04 seconds for seeds 42, 43 and 44 respectively, excluding data loading and original training.

## Mean and sample standard deviation over three seeds

| Input | ACC | NMI | ARI | Purity |
|---|---|---|---|---|
| signals | 0.5570 ± 0.0255 | 0.6039 ± 0.0101 | 0.5056 ± 0.0217 | 0.6117 ± 0.0086 |
| mlp | 0.4613 ± 0.0106 | 0.4257 ± 0.0040 | 0.3571 ± 0.0258 | 0.4970 ± 0.0075 |
| mlp+signals | 0.5063 ± 0.0214 | 0.5296 ± 0.0081 | 0.4122 ± 0.0254 | 0.5340 ± 0.0036 |
| lstm | 0.5800 ± 0.0786 | 0.5785 ± 0.0380 | 0.4726 ± 0.0447 | 0.6053 ± 0.0690 |
| lstm+signals | 0.5973 ± 0.0658 | 0.5910 ± 0.0354 | 0.4822 ± 0.0439 | 0.6193 ± 0.0647 |

## Paired differences

Subtract within seed before calculating the mean and sample SD. Parentheses give strict wins for the first input.

| Difference | ACC | NMI | ARI | Purity |
|---|---|---|---|---|
| mlp+signals minus mlp | +0.0450 ± 0.0265 (3/3) | +0.1039 ± 0.0041 (3/3) | +0.0551 ± 0.0166 (3/3) | +0.0370 ± 0.0044 (3/3) |
| lstm+signals minus lstm | +0.0173 ± 0.0179 (3/3) | +0.0125 ± 0.0106 (3/3) | +0.0096 ± 0.0079 (3/3) | +0.0140 ± 0.0113 (3/3) |
| mlp+signals minus signals | -0.0507 ± 0.0388 (0/3) | -0.0742 ± 0.0156 (0/3) | -0.0934 ± 0.0082 (0/3) | -0.0777 ± 0.0050 (0/3) |
| lstm+signals minus signals | +0.0403 ± 0.0609 (2/3) | -0.0128 ± 0.0339 (2/3) | -0.0234 ± 0.0555 (2/3) | +0.0077 ± 0.0680 (1/3) |

## Interpretation

Adding the fixed summaries improved ACC, NMI and purity for both encoders on all three draws. ARI also improved in every pair. These metrics share predictions and the draws reuse HAR recordings. The positive differences are descriptive, not independent replications.

Signal summaries alone exceeded the augmented MLP on every metric for every seed. The augmented LSTM led on mean ACC and purity, but its purity advantage over summaries alone came from seed 43. On NMI and ARI its losses to summaries on seed 42 outweighed small gains on the other two draws.

The pilot meets the stated within-encoder screen. Evaluate the unchanged transform on the 5,000-window HAR checkpoints for seeds 42–46. Retain the summary-only comparison and report all paired differences. This larger check also changes training duration and reuses the same underlying data, so it cannot establish external generalization. Keep these exploratory scores separate from the controlled baseline tables.
