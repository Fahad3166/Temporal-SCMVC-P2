# Does one sensor view justify an LSTM?

This exploratory screen limits the final model to at most one recurrent encoder. The question is whether choosing its location beats a random placement at the same recurrent count. One LSTM is a design constraint, not a measured latency guarantee. The all-MLP fallback is allowed. Uniform LSTM is an unrestricted reference. Keep the existing TCN comparisons in the 5,000-window study.

## Selection before evaluation

1. Draw 1,000 baseline windows without replacement. Use a common permutation to fit disposable all-MLP and all-LSTM reconstruction models on 640 positions for one epoch each. Split the remaining positions into two groups of 180. They can share participants or overlapping signal with the fit positions. This is a transductive diagnostic.
2. Within each group, center each encoder's feature matrix Z across windows. Normalize the Gram matrix ZZ^T by its Frobenius norm. The inner product of two normalized matrices is linear centered kernel alignment (CKA). For each view v, average the normalized matrices of both families on all OTHER views to obtain R. Agreement A is the Frobenius inner product with R, equivalent to the mean pairwise CKA.
3. Compute G = A(LSTM) minus A(MLP) on the original samples. Compute D = A(LSTM) minus its average agreement after four independent block permutations. Split each window into five consecutive blocks. Permute their order separately per window, preserving channels together and leaving the other views unchanged. This perturbs boundaries as well as temporal order. D measures sensitivity, not causal evidence of useful order.
4. Require G and D to be strictly positive in both groups. Among eligible views choose the largest minimum G across groups, breaking exact ties by loader order. Otherwise use all MLP. This sign check is a heuristic, not a statistical test. Save positions and routing.json before evaluating any models. The selector receives sensor tensors, no labels. Some loaders use activity annotations in preparing windows.
5. Discard probe weights. Train all MLP, all LSTM and each one-LSTM placement from its matched initialization on the same 1,000 positions. Retain the original SCMVC heads, batch order, batch size 64, one CPU thread, 10 reconstruction and 15 joint epochs. Report joint epoch 15 only. The selected model reuses its exact control run. No selection using ACC, NMI, ARI or purity.

## Analysis plan

Start with HAR, then PAMAP2 for a contrasting baseline ranking. Use seeds 42, 43 and 44 separately. These are development datasets and seeds. The earlier baseline observations informed this design. Do not pool pilot scores with the full protocol.

Primary diagnostic per seed is selected ACC minus the expected ACC of uniform random placement with the same recurrent count. Compute that expectation exactly by averaging all single-LSTM positions. On fallback both policies use all MLP, giving zero difference by construction. Report fallback frequency and all paired differences. If all runs fall back, the selector has demonstrated no placement benefit. Report the other metrics and comparisons with both uniform references. A clean-only ablation applies the same rule without requiring positive D. It reuses the saved probes. The sign reversal in a short HAR integration check motivated this exploratory ablation.

Report probe time plus the selected training/evaluation run. The clean-only ablation is charged the same probe time. Fixed and random policies need no probe. Common loading and experimental enumeration are excluded from policy times. View widths and actual costs may differ across placements. Report parameters separately. A short pilot can screen out weak ideas. A favorable result still requires a matched full-budget comparison, including the strongest fixed baseline. Do not choose a route using labels.

## One seed per command

Use a separate checkout while the controlled WISDM branch is active. Run the check and preview first. Run training separately from any timed baseline workload.

```sh
python temporal_scmvc/check_mlp_lstm.py
python temporal_scmvc/pilot_mlp_lstm.py --dataset har --seed 42 --plan
caffeinate -i python -u temporal_scmvc/pilot_mlp_lstm.py --dataset har --seed 42
```

Repeat the last command separately for 43 and 44. Then run

```sh
python temporal_scmvc/summarize_mlp_lstm.py --dataset har
```

Outputs live in p2_results/mlp_lstm_1000_v1/DATASET/SEED. Existing folders are protected against overwrite. View numbers start at zero. Only metrics, timing, histories, positions and metadata are saved. No model checkpoints are required for this screen.

## Related work and limits

- [Kornblith et al., ICML 2019](https://proceedings.mlr.press/v97/kornblith19a.html) describe CKA for representation comparison. Similarity alone does not establish clustering quality.
- [Trosten et al., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Trosten_Reconsidering_Representation_Alignment_for_Multi-View_Clustering_CVPR_2021_paper.html) identify drawbacks of distribution alignment. Our selector scores agreement without adding an alignment loss. Common nuisance signals could still drive agreement.
- [TS-TCC, IJCAI 2021](https://www.ijcai.org/proceedings/2021/324) uses time-series perturbations in contrastive learning. Here permutations occur only in the probe.
- [EASEMVC, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Xiao_EASEMVCEfficient_Dual_Selection_Mechanism_for_Deep_Multi-View_Clustering_CVPR_2025_paper.pdf) studies selection in deep multi-view clustering. Here every sensor view remains present.
- [MicroNAS](https://arxiv.org/abs/2310.18384) studies memory and latency constraints for time-series classification. This pilot uses a simpler architectural constraint and measures runtime separately.

The candidate contribution is testing a conservative placement rule with an explicit fallback and exhaustive matched controls in SCMVC. This focused review does not establish priority or novelty.
