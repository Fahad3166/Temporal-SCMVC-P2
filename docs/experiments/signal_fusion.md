# Do multiscale signal summaries complement the learned embedding?

This exploratory comparison changes the clustering input after training. It is separate from encoder placement. Use the existing final MLP and LSTM checkpoints from each HAR order pilot seed (42, 43 and 44). The official baseline remains unchanged. Run from the repository root, one seed at a time.

```sh
python temporal_scmvc/compare_signal_fusion.py --source pilot --dataset har --seed 42
```

The same command with --source full supports HAR, MHEALTH and PAMAP2 at 5,000 windows after the pilot. Do not mix the two training schedules. The script reads local checkpoints and writes regenerated indices only in a temporary directory. Replaying full checkpoints still requires loading the dataset. On both paths, the script checks paired indices, subjects, starts and labels, then requires all four baseline metrics to match the saved record within absolute tolerance 1e-6. A mismatch stops the comparison.

## Fixed transform

For each channel, compute the window mean, population standard deviation and root mean square of differences at lags 1, floor(T/8) and floor(T/4). These describe level, spread and the magnitude of change over three intervals. Reversing a whole window leaves them unchanged. They cannot distinguish movement direction. The lags are relative to window length and do not imply equal physical durations across datasets.

Standardize each feature across the sampled pool. Normalize rows per view, concatenate views and normalize again to get S. Compare S alone, each original normalized fused embedding H alone, and the normalized concatenation of H and S. With nonzero unit blocks, the combined squared Euclidean distance is the average of the two squared distances. No learned weight or ground-truth label enters this transform. Scaling uses the full sample, so evaluation is transductive.

Use the same cluster count and KMeans settings for all inputs. Report ACC, NMI, purity and ARI for every draw. Compare each augmented model with its own baseline and with S alone. The target is positive mean paired differences on ACC, NMI and purity together. Report individual declines and ARI even if the target is met. A gain over one weak encoder does not establish a gain over the strongest fixed baseline. Do not optimize the weights or select a checkpoint on reported scores.

## Engineering check only

A separate Linux HAR seed 42 integration check used 1,000 windows and one epoch in each phase. Both original checkpoint scores reproduced. The single-epoch test harness admitted epoch 1. The released command requires epoch 15 for pilot and 50 for full. These development observations motivated further testing and are excluded from both studies.

| Input | ACC | NMI | Purity | ARI |
|---|---:|---:|---:|---:|
| Summaries | 0.5790 | 0.6056 | 0.6210 | 0.5243 |
| MLP | 0.5690 | 0.5122 | 0.5790 | 0.4151 |
| MLP plus summaries | 0.6140 | 0.5710 | 0.6260 | 0.4713 |
| LSTM | 0.6200 | 0.6003 | 0.6820 | 0.4910 |
| LSTM plus summaries | 0.6220 | 0.5739 | 0.6390 | 0.4667 |

There is no claim of novelty or consistent improvement from this check. In particular, summaries alone had the highest NMI and ARI here.
