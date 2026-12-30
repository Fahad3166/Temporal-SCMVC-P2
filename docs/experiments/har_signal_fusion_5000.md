# HAR signal fusion on 5,000 windows

The [25 score rows](har_signal_fusion_5000.csv) come from five Mac runs of the [fixed protocol](signal_fusion.md) at 24607c4. Each seed used the same 5,000 HAR training windows across inputs. Both baseline replays matched on every seed. The learned embeddings came from frozen checkpoints after 30 reconstruction and 50 joint epochs. The signals control used the same windows without a checkpoint. The [1,000-window pilot](har_signal_fusion_1000.md) used a shorter schedule and is reported separately.

## Mean and sample standard deviation over seeds 42–46

| Input | ACC | NMI | ARI | Purity |
|---|---|---|---|---|
| signals | 0.5746 ± 0.0057 | 0.6080 ± 0.0036 | 0.5226 ± 0.0059 | 0.6261 ± 0.0040 |
| mlp | 0.4920 ± 0.0376 | 0.4207 ± 0.0415 | 0.3573 ± 0.0212 | 0.5155 ± 0.0227 |
| mlp+signals | 0.5408 ± 0.0166 | 0.5245 ± 0.0118 | 0.3971 ± 0.0170 | 0.5511 ± 0.0110 |
| lstm | 0.6630 ± 0.0584 | 0.6287 ± 0.0588 | 0.4985 ± 0.0738 | 0.6662 ± 0.0610 |
| lstm+signals | 0.7248 ± 0.0178 | 0.6949 ± 0.0154 | 0.5782 ± 0.0235 | 0.7306 ± 0.0149 |

## Paired differences

Each row reports the mean and sample SD of within-seed differences computed before rounding. Parentheses give strict wins for the first input.

| Difference | ACC | NMI | ARI | Purity |
|---|---|---|---|---|
| mlp+signals minus mlp | +0.0489 ± 0.0241 (5/5) | +0.1038 ± 0.0305 (5/5) | +0.0398 ± 0.0066 (5/5) | +0.0356 ± 0.0126 (5/5) |
| lstm+signals minus lstm | +0.0618 ± 0.0536 (5/5) | +0.0661 ± 0.0527 (5/5) | +0.0797 ± 0.0659 (5/5) | +0.0644 ± 0.0563 (4/5) |
| mlp+signals minus signals | -0.0337 ± 0.0169 (0/5) | -0.0835 ± 0.0087 (0/5) | -0.1255 ± 0.0123 (0/5) | -0.0750 ± 0.0085 (0/5) |
| lstm+signals minus signals | +0.1502 ± 0.0196 (5/5) | +0.0868 ± 0.0153 (5/5) | +0.0556 ± 0.0234 (5/5) | +0.1046 ± 0.0160 (5/5) |

## Interpretation

Adding the summaries to LSTM improved mean ACC, NMI and purity together. ACC gains were 0.0064, 0.0008, 0.1108, 0.0918 and 0.0992 in seed order. Most of the gain came from seeds 44–46, where the original LSTM had lower ACC. The only decline across the four metrics was purity on seed 43, from 0.7334 to 0.7324.

LSTM with summaries exceeded summaries alone on all four metrics for every seed. MLP with summaries improved over MLP on every pair but fell below summaries alone throughout. This supports a complementary role for the LSTM embedding on these HAR draws.

Feature extraction and clustering took 8.47, 8.46, 8.33, 8.16 and 8.63 seconds in seed order, excluding data loading and original training. The transform adds features without retraining.

The sampled pools can overlap and feature scaling uses the full pool. These results describe transductive clustering on HAR. Evaluate the unchanged transform on MHEALTH and PAMAP2 to assess whether the gains recur across datasets.
