# Which HAR views benefit from a TCN?

This exploratory follow-up uses the [1,000-window pilot](har_order_1000.md). We designed it after seeing the pilot scores. The question is whether encoder placement adds value at a fixed model size. Report all assignments, including negative results.

Keep the Mac pilot environment and original HAR files. Use the same comparison commit for seeds 42, 43 and 44. Run one seed at a time from the repository root, after other training stops.

```bash
python temporal_scmvc/compare_har_routes.py plan --seed 42
caffeinate -i python -u temporal_scmvc/compare_har_routes.py run --seed 42
```

The plan checks the original protocol at 3982fe2, temporal model records, histories, checkpoint presence and matching indices, subjects, starts and labels. It does not retrain models or verify the raw signals byte for byte. It expects the original local pilot directory. Repeat for 43 and 44 separately. Each draw reuses the two uniform temporal models and the frozen mixed assignment. Train only the five missing placements. MLP remains a separate pilot reference.

Use 10 reconstruction epochs and 15 joint epochs, 15 batches of 64 per epoch, one CPU thread and the pilot's encoder initialization and shared layers. Report joint epoch 15 on all 1,000 windows. The order is total acceleration, body acceleration, body gyroscope. The router's probe time remains separate.

Results go to `p2_results/har_routes_1000/<seed>/`. After interruption rerun the same command once the previous process has stopped. Completed assignments are checked and reused. An interrupted assignment starts from scratch and its partial directory stays on disk. Run only one process per seed.

After all three seeds run:

```bash
python temporal_scmvc/summarize_har_routes.py
```

The summary includes scores and paired differences with both uniform baselines. The primary diagnostic is router ACC minus the mean ACC of the other two placements with the same encoder counts for that seed. Report the three differences, mean and sample SD, plus NMI, ARI and purity. This contrasts placement at equal parameter count. Comparisons with uniform baselines also change model size. No label-based route selection. Any best observed placement is descriptive only. These overlapping training windows cannot establish generalization to new subjects.
