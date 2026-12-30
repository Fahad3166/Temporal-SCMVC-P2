# MHEALTH signal fusion on 5,000 windows

The [25 score rows](mhealth_signal_fusion_5000.csv) come from five Mac runs using the [fixed protocol](signal_fusion.md). Each seed used the same 5,000 windows across all five inputs, with three views of 8, 8 and 7 channels and 50 steps per window. Both baseline replays matched on every seed. The frozen MLP and LSTM checkpoints came from 30 reconstruction and 50 joint epochs. The signals control used the summaries alone without a checkpoint.

## Mean and sample standard deviation over seeds 42–46

| Input | ACC | NMI | ARI | Purity |
|---|---|---|---|---|
| signals | 0.6598 ± 0.0292 | 0.7277 ± 0.0072 | 0.5608 ± 0.0114 | 0.7000 ± 0.0130 |
| mlp | 0.4744 ± 0.0189 | 0.5390 ± 0.0264 | 0.3436 ± 0.0220 | 0.5108 ± 0.0222 |
| mlp+signals | 0.5412 ± 0.0149 | 0.6301 ± 0.0099 | 0.4360 ± 0.0178 | 0.5831 ± 0.0099 |
| lstm | 0.5744 ± 0.0182 | 0.6611 ± 0.0143 | 0.4654 ± 0.0219 | 0.6033 ± 0.0140 |
| lstm+signals | 0.6019 ± 0.0112 | 0.7000 ± 0.0077 | 0.5123 ± 0.0154 | 0.6391 ± 0.0137 |

## Paired differences

We subtracted scores within each seed before rounding. Each entry gives the mean and sample SD of five differences. Parentheses show how often the first input scored higher.

| Difference | ACC | NMI | ARI | Purity |
|---|---|---|---|---|
| mlp+signals minus mlp | +0.0668 ± 0.0203 (5/5) | +0.0911 ± 0.0201 (5/5) | +0.0924 ± 0.0119 (5/5) | +0.0724 ± 0.0164 (5/5) |
| lstm+signals minus lstm | +0.0274 ± 0.0168 (5/5) | +0.0389 ± 0.0091 (5/5) | +0.0469 ± 0.0178 (5/5) | +0.0358 ± 0.0194 (5/5) |
| mlp+signals minus signals | -0.1186 ± 0.0422 (0/5) | -0.0976 ± 0.0070 (0/5) | -0.1248 ± 0.0136 (0/5) | -0.1168 ± 0.0174 (0/5) |
| lstm+signals minus signals | -0.0579 ± 0.0376 (0/5) | -0.0278 ± 0.0057 (0/5) | -0.0485 ± 0.0211 (0/5) | -0.0608 ± 0.0248 (0/5) |

## Interpretation

Adding the summaries improved both encoders on all four metrics in every seed. For LSTM, the mean ACC gain was 2.74 percentage points. Summaries alone still beat both combinations on every metric in every seed, leading LSTM plus summaries by 5.79 percentage points in mean ACC.

On [HAR](har_signal_fusion_5000.md), LSTM plus summaries beat summaries alone on all four metrics across all five seeds. The opposite ordering on MHEALTH makes the summaries-only control essential when assessing the contribution of the learned embedding. These results leave open whether a label-free weighting rule could improve on fixed fusion. Keep the weights fixed for the PAMAP2 comparison.

Feature extraction and clustering took 4.37, 4.00, 4.04, 4.17 and 4.34 seconds in seed order, excluding data loading and original training. The draws can share windows and scaling uses the full sampled pool. The comparison measures transductive clustering on MHEALTH and does not establish performance on unseen subjects.
