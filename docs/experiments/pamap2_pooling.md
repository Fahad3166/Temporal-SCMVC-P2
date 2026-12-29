# Does coarse timing help PAMAP2 clustering?

We designed this exploratory comparison after seeing the first two 5,000-window baseline draws. Keep those runs separate. The question is whether distinguishing early from late hidden activations helps either encoder.

## Comparisons

For each of seeds 42–44, sample 1,000 windows uniformly without replacement from the 77,506 baseline windows. All seven models use one loaded dataset, the same mini-batch permutations, one CPU thread, 10 reconstruction epochs and 15 joint epochs. Each epoch uses 15 complete batches of 64. Score all 1,000 windows at joint epoch 15. Use the existing SCMVC heads, optimizer and loss. Keep bounded HR interpolation off.

Train a fresh flattened MLP reference. For each of LSTM and TCN compare three summaries of the hidden trajectory, applied to all four views.

- Global uses the original mean and maximum.
- Halves concatenates the means of steps 1–25 and 26–50 in order.
- Sorted concatenates the smaller and larger of those two means separately per channel. This keeps both numbers but removes their early/late labels and can change cross-channel alignment.

All three have width twice the hidden size and share initial weights within each family. Encoder states themselves can carry order information. Swapping halves of the hidden trajectory is different from swapping raw signal blocks before encoding.

The primary comparison is paired ACC for halves minus global within each family. Report halves minus sorted to check the timing explanation. Include NMI, ARI and purity, each seed and sample SD. If both alternatives improve similarly, the evidence for retaining early/late labels is weak. Check the matched MLP gap before interpreting the original observation. The short pilot cannot explain a longer run by itself. Avoid choosing a family, seed or epoch using labels.

Temporal segment pooling has precedents, including [structured segment networks](https://dahua.site/publications/dhl19_ssn_ijcv.pdf). This is an ablation, not a novelty claim.

## Run after the baseline process exits

Use the repository root and keep the same pilot revision. Run one seed per invocation. Repeat the training command separately for 43 and 44.

```bash
python temporal_scmvc/check_pamap2_pooling.py
caffeinate -i python -u temporal_scmvc/pamap2_pooling.py --seed 42
```

The check uses synthetic inputs and a temporary directory. Training writes to `p2_results/pamap2_pooling_1000/<seed>`. After an interruption, wait for the process to exit and rerun that seed. The script reuses completed cases with matching protocol and input digest and restarts the interrupted case. Partial attempts stay separate. Avoid concurrent invocations for the same seed.

After all three draws run `python temporal_scmvc/summarize_pamap2_pooling.py`. A blank subtract column denotes scores. Other rows subtract the named reference within seed. These are exploratory transductive comparisons with possible overlapping windows.
