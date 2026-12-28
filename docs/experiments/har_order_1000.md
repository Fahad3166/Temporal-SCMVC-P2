# HAR pilot with 1,000 windows

This exploratory comparison supersedes the sample counts in [the initial probe notes](temporal_order_pilot.md) for this pilot only. The standalone 5,000-window probe is a different experiment. HAR baseline results were already known when this protocol was written.

## Run one seed

Use the repository root, the existing SCMVC environment and the HAR training partition. Keep the same revision for seeds 42, 43 and 44. Run each seed separately. The test command does not train a pilot.

```bash
python temporal_scmvc/check_har_pilot.py
caffeinate -i python -u temporal_scmvc/run_har_pilot.py --seed 42
```

On other platforms omit `caffeinate -i`. Each seed has its own directory in `p2_results/har_order_1000`. The script refuses to overwrite an existing directory. For an independent repeat, supply a fresh `--root`. Preserve incomplete outputs when diagnosing failures.

## What is fixed

- Draw 1,000 training windows uniformly without replacement. Check the index archive against the seeded draw from 7,352 training rows. Use grouped views in the order total acceleration, body acceleration, body gyroscope.
- Fit one disposable reconstruction model per temporal family for 10 batches of 64. Use the same 640 positions for both. Score on the remaining 360 positions. Positions are distinct, but subjects and underlying signal segments can overlap. Standardization uses all 1,000 windows. This is a transductive study.
- Compare each candidate's linear CKA with the clean representations from both families in each other view. Subtract mean agreement after four independent five-block shuffles of the candidate view. Keep the candidate with the larger drop. Ties use LSTM for its lower parameter count. Record nonpositive scores and ties. Do not force a mixed assignment. Save routing.json before evaluating any clustering.
- Discard probe weights. Initialize MLP, TCN, LSTM and the selected routing from scratch. Use the controlled decoders, projection and fusion throughout. The corresponding fixed model supplies each encoder's initial parameters. Use the same batch permutations, seed and one PyTorch CPU thread for all four runs.
- Use 10 reconstruction epochs and 15 joint epochs, Adam, learning rates 0.0003 and 0.00009, weight decay 0.00001, temperature 1, feature dimensions 64 and 20. Shuffling yields 15 complete batches (960 windows) per epoch. Score all 1,000 windows once at joint epoch 15 with K=6 and ten k-means++ starts. No checkpoint, route or seed selection uses clustering scores. Route estimation adds computation, recorded separately from model time.
- Save scores, training histories, final weights, positions, indices, versions and timing. Require a complete.json with four rows. Uniform routes must reproduce the corresponding fixed run's final metrics exactly.

## Interpretation

Inspect each view's four drops, their signs, paired margins, and the 16 shuffled-correspondence controls. Flag weak evidence when both gains are nonpositive or the preferred family changes across perturbations. Record route frequencies across all three seeds. Reject invalid or collapsed features and investigate skipped updates. If every assignment is uniform, report that the pilot supplied no distinct mixed model.

Report paired final differences against every fixed model over all three seeds. These are exploratory observations. Do not compare directly with 5,000-window scores, select the best seed or decide whether to report a run from its accuracy. A separate full comparison would require equally sampled controls, additional probe cost, and ablations for clean agreement and random assignments. This pilot alone cannot establish novelty or generalization to unseen subjects.

## Results for seeds 42–44

The [12 final scores](har_order_1000_results.csv) come from the Mac terminal output at joint epoch 15. All runs reported zero skipped batches. The table gives means and sample standard deviations across seeds. Each difference uses the fixed model from the same seed before averaging.

| Model or paired difference | ACC | NMI | ARI | PUR |
|---|---:|---:|---:|---:|
| MLP | 0.4613 ± 0.0106 | 0.4257 ± 0.0040 | 0.3571 ± 0.0258 | 0.4970 ± 0.0075 |
| TCN | 0.6203 ± 0.0816 | 0.6037 ± 0.0303 | 0.4970 ± 0.0293 | 0.6377 ± 0.0673 |
| LSTM | 0.5800 ± 0.0786 | 0.5785 ± 0.0380 | 0.4726 ± 0.0447 | 0.6053 ± 0.0690 |
| Routed | 0.5547 ± 0.0359 | 0.5731 ± 0.0064 | 0.4516 ± 0.0279 | 0.5797 ± 0.0084 |
| Routed − MLP | 0.0933 ± 0.0406 | 0.1474 ± 0.0103 | 0.0945 ± 0.0289 | 0.0827 ± 0.0122 |
| Routed − TCN | -0.0657 ± 0.0458 | -0.0305 ± 0.0363 | -0.0455 ± 0.0559 | -0.0580 ± 0.0593 |
| Routed − LSTM | -0.0253 ± 0.1142 | -0.0053 ± 0.0317 | -0.0210 ± 0.0370 | -0.0257 ± 0.0774 |

Routing beat MLP on all four metrics for every seed. TCN had the highest mean on each metric. Routed ACC trailed TCN by 7.8, 1.5 and 10.4 percentage points for seeds 42, 43 and 44. Against LSTM, routed ACC changed by +0.3, −15.1 and +7.2 points. These three draws provide little support for scaling up this rule on HAR.

### What drove the decisions

The [paired drops](har_order_1000_drops.csv) are transcribed from the routing logs to nine decimal places. Gains are means of the rounded drops. All nine choices agree with the frozen routes. The last column counts shuffles where the selected encoder had the larger drop. The probe took 58.50, 58.50 and 58.96 seconds, respectively, in addition to the model times in the results file.

- Total acceleration (view 0) used LSTM three times. Both gains were negative each time, so shuffling actually increased average agreement for both encoders.
- Body acceleration (view 1) used TCN three times. It won 3, 4 and 1 of the four paired shuffles. For seed 44 the third shuffle alone reversed the average preference. The TCN gain (0.000429) was also close in magnitude to the shuffled-correspondence standard deviation (0.000410). The 16 controls are descriptive.
- Body gyroscope (view 2) used LSTM, TCN and LSTM. The seed changes both the sampled windows and model initialization, so the cause of the switch remains unclear.

These results describe a short transductive pilot. The next comparison should isolate the value of assigning a specific encoder to a specific view by holding the number of TCN and LSTM encoders fixed and permuting their placement.
