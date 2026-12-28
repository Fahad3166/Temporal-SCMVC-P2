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
