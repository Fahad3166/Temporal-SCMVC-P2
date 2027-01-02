# Choosing the LSTM weight by partition stability

This exploratory follow-up uses the [fixed signal summaries](signal_fusion.md) and frozen final LSTM embeddings. No model is retrained. Run from the repository root with one seed per command.

```sh
python temporal_scmvc/check_adaptive_fusion.py
python temporal_scmvc/adaptive_fusion.py --source pilot --dataset har --seed 42
```

## Decision rule

For unit rows H and S, concatenate sqrt(alpha) H and sqrt(1-alpha) S. Squared distances then weight the two blocks by alpha and 1-alpha. Test 0, 0.25, 0.5, 0.75 and 1. Reuse the original endpoint arrays and equal-weight implementation for numerical consistency.

For each of five seeded random permutations, fit two KMeans models on disjoint 40% subsets with three initializations each. Predict on the remaining 20% and measure adjusted Rand agreement between the predictions. Use identical partitions and random seeds across weights. Choose the largest mean agreement, breaking exact ties toward smaller alpha. The cluster count is known. The selector receives no activity labels. Windows may overlap across splits and the embeddings and scaling use the full sample, so this measures clustering stability within a pool.

After choosing, cluster the entire pool separately at each weight using the original ten initializations. Verify both original encoder replays and report every weight, split agreement and external score. Only the row marked selected=1 represents the adaptive method. Check alpha 0, 0.5 and 1 against saved signal-only, equal fusion and LSTM scores. Never substitute the best label-based row.

## Evaluation sequence

1. Check HAR pilot seeds 42–44 on the existing 1,000-window checkpoints (10 reconstruction and 15 joint epochs).
2. Evaluate the unchanged selector with --source full on HAR, MHEALTH and PAMAP2 for seeds 42–46 (5,000 windows, 30 and 50 epochs). These datasets motivated the design. Keep the two schedules separate.
3. Freeze the rule before inspecting WISDM fusion scores. Use the same full settings and file limit of 20 per view. This is a new dataset check for the selector, not a held-out subject test.

Report mean and sample SD of within-seed differences against every constant weight, plus wins and selected weight frequencies. Evaluate ACC, NMI and purity jointly and report ARI even when it falls. Report selection cost separately. Stable partitions can reflect subject or sensor characteristics unrelated to activity. An improvement over LSTM alone is insufficient to claim an advantage over fixed fusion or summaries alone.

A Linux integration check used an isolated copy accepting one-epoch HAR development checkpoints. Both replays matched and the selected weight differed from the highest-ACC weight. Exclude this check from the pilot and full results.
