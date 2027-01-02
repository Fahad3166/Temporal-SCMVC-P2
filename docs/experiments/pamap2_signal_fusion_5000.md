# PAMAP2 signal fusion on 5,000 windows

The [25 scores](pamap2_signal_fusion_5000.csv) follow the [fixed protocol](signal_fusion.md) with baseline heart-rate preprocessing. Each Mac run compared five clustering inputs on the same 5,000 windows of 50 steps across four views (1, 17, 17 and 17 channels). Both baseline replays matched on each seed. The frozen checkpoints used 30 reconstruction and 50 joint epochs. The signals control used no checkpoint.

## Mean and sample standard deviation over seeds 42–46

| Input | ACC | NMI | ARI | Purity |
|---|---|---|---|---|
| signals | 0.5533 ± 0.0408 | 0.5457 ± 0.0167 | 0.4222 ± 0.0194 | 0.5971 ± 0.0363 |
| mlp | 0.4933 ± 0.0145 | 0.4907 ± 0.0140 | 0.3552 ± 0.0158 | 0.5386 ± 0.0176 |
| mlp+signals | 0.5030 ± 0.0118 | 0.5098 ± 0.0146 | 0.3694 ± 0.0110 | 0.5439 ± 0.0143 |
| lstm | 0.4356 ± 0.0114 | 0.4347 ± 0.0090 | 0.3175 ± 0.0091 | 0.4771 ± 0.0153 |
| lstm+signals | 0.4619 ± 0.0133 | 0.4915 ± 0.0053 | 0.3548 ± 0.0123 | 0.5228 ± 0.0098 |

## Paired differences

Each entry gives the mean and sample SD of differences calculated within seed before rounding. Parentheses count strict wins for the first input.

| Difference | ACC | NMI | ARI | Purity |
|---|---|---|---|---|
| mlp+signals minus mlp | +0.0097 ± 0.0147 (3/5) | +0.0191 ± 0.0112 (5/5) | +0.0142 ± 0.0103 (4/5) | +0.0053 ± 0.0203 (3/5) |
| lstm+signals minus lstm | +0.0263 ± 0.0182 (5/5) | +0.0568 ± 0.0100 (5/5) | +0.0373 ± 0.0112 (5/5) | +0.0456 ± 0.0202 (5/5) |
| mlp+signals minus signals | -0.0502 ± 0.0507 (1/5) | -0.0359 ± 0.0293 (1/5) | -0.0528 ± 0.0287 (0/5) | -0.0532 ± 0.0483 (1/5) |
| lstm+signals minus signals | -0.0914 ± 0.0427 (0/5) | -0.0542 ± 0.0174 (0/5) | -0.0673 ± 0.0241 (0/5) | -0.0744 ± 0.0310 (0/5) |

Adding summaries to MLP reduced ACC and purity on seeds 43 and 44 and ARI on seed 44. On seed 46, MLP plus summaries beat summaries alone by 0.0068 ACC, 0.000332 NMI and 0.0048 purity, while ARI fell by 0.0129. Summaries alone led every mean metric and had the greatest ACC variability across seeds.

Feature extraction and clustering took 6.33, 6.39, 6.43, 6.92 and 6.33 seconds in seed order, excluding data loading and original training.

## What does the LSTM embedding add?

Across [HAR](har_signal_fusion_5000.md), [MHEALTH](mhealth_signal_fusion_5000.md) and PAMAP2, adding summaries to LSTM improved ACC, NMI and ARI in 15 of 15 dataset and seed pairs and purity in 14. Relative to summaries alone, equal-weight LSTM fusion gained 15.02 accuracy percentage points on HAR and lost 5.79 on MHEALTH and 9.14 on PAMAP2. The sampled pools can overlap within each dataset. These are descriptive comparisons of transductive clustering.

A follow-up should test whether a label-free rule can choose between summaries alone and equal-weight LSTM fusion. Keep both fixed controls and test the rule unchanged on WISDM after development. The results here do not establish that such a rule will work.
