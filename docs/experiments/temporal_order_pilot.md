# Does temporal order help a view agree with the other sensors?

This is an exploratory proposal. We have already seen HAR baseline scores and some MHEALTH results. Freeze the rule before collecting comparative results. Do not select block counts, seeds or routes using activity scores.

## Pilot

Run `python temporal_scmvc/probe_temporal_order.py --dataset har --seed 42` from the repository root on the pilot branch. Use a fresh --root for a repeat. The script creates a separate order_pilot directory and never trains the final clustering model.

1. Reuse the baseline draw of 5,000 windows. Select 1,024 probe training positions and 512 disjoint scoring positions with a separate reproducible random generator. Windows can still overlap in source observations. The loaders use the original benchmark preprocessing, including its annotations and normalization.
2. Fit one disposable all-TCN and one all-LSTM reconstruction model for 16 batches each with identical batch order. Use the controlled SCMVC decoders. Freeze the encoders in evaluation mode.
3. For each encoder and view, form a centered linear Gram matrix across the 512 windows and normalize by its Frobenius norm. The inner product of two such matrices is linear centered kernel alignment (CKA).
4. Average the clean kernels of both candidates from every other view. The inner product with this reference is mean cross-view CKA. Exclude both encoders of the target view.
5. Split each target window into five consecutive blocks as evenly as possible. Permute the blocks within the window, keeping channels together. Use four draws, shared between candidate families. Keep the references clean.
6. Score each candidate by its clean alignment minus mean alignment after shuffling. Propose the larger score within each view. Flag ties. Report both raw gains, including negatives. A negative gain does not support a claim that order helps. Compare with 16 random permutations of reference window identities as a descriptive control. These are not independent samples or a significance test.

## Before full training

Check gains, sign, variation across shuffles and route stability over seeds. Check whether pairing randomization removes the effect. Do not force a mixed assignment. If every route is uniform, report that outcome. Abrupt block boundaries, subject identity, sensor redundancy and weak reconstruction probes can all affect this score. It measures sensitivity to this intervention, not causal dependence on temporal order.

If the pilot warrants testing, reinitialize a controlled network with the selected per-view encoders. Keep the original decoder, projection, fusion, normalization, batch order and 30 + 50 schedule. Include a regression test that uniform assignments reproduce their controlled counterparts. Report probe time separately and in total cost. Evaluate only the fixed final epoch for comparisons. Compare with fixed baselines, clean alignment alone and random assignments matched for the number of TCN views where possible. Report every seed, paired differences and route frequencies. Treat HAR and MHEALTH as exploratory.

## Related methods

- Wu et al., [Self-Weighted Contrastive Fusion for Deep Multi-View Clustering](https://par.nsf.gov/servlets/purl/10545738).
- Kornblith et al., [Similarity of Neural Network Representations Revisited](https://proceedings.mlr.press/v97/kornblith19a.html).
- Eldele et al., [Time-Series Representation Learning via Temporal and Contextual Contrasting](https://ijcai.org/proceedings/2021/324).

The contribution under investigation is using the change in cross-view alignment to choose a temporal encoder for each view. Establishing novelty requires a broader search and controlled experiments.
