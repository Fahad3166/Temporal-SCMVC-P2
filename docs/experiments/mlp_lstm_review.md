# Testing selective recurrence in Temporal SCMVC

## Question and scope

With at most one recurrent view, does a rule using only paired sensor windows choose a more useful placement than a uniform random choice? The [pilot protocol](mlp_lstm_1000.md) uses every available sensor view. The architecture is fixed once per sampled dataset and seed, before joint training. This is a restriction on the number of recurrent encoders. It imposes no hard wall-clock or memory bound.

## How the proposal relates to existing work

| Prior work | Relevant idea | What this experiment tests |
|---|---|---|
| [Wu et al., SCMVC](https://github.com/SongwuJob/SCMVC) | Self-weighted contrastive fusion for multi-view clustering | Keep the projection, decoder, fusion and loss design fixed while assigning encoders. |
| [He et al., CSMVC](https://doi.org/10.1109/TCYB.2021.3083592) | Multivariate time-series clustering via graph-derived views and factorization | Start with supplied sensor groups and compare alternative ways of encoding them. CSMVC and SCMVC are distinct methods. |
| [Contrastive learning-based multi-view clustering for incomplete multivariate time series](https://www.sciencedirect.com/science/article/pii/S1566253524005906) | Joint recovery and clustering with incomplete time series | Keep preprocessing fixed. The architecture comparison does not estimate the effect of missing-value recovery. |
| [Liu et al., Are Labels Necessary for Neural Architecture Search?](https://arxiv.org/abs/2003.12056) | Unsupervised objectives can inform architecture ranking | Test whether a small reconstruction probe predicts the utility of recurrent placement after contrastive training. |
| [Zheng et al., RMI-NAS](https://openaccess.thecvf.com/content/CVPR2022/papers/Zheng_Neural_Architecture_Search_With_Representation_Mutual_Information_CVPR_2022_paper.pdf) | Rank architectures via representation comparisons to a reference | Each candidate is compared with the same set of other sensor views. No known high-accuracy teacher is required. |
| [Panda et al., AdaMML](https://arxiv.org/abs/2105.05165) | Select modalities per segment to reduce computation in video recognition | Retain every view and decide where to use recurrence once per draw. |
| [Kornblith et al., CKA](https://proceedings.mlr.press/v97/kornblith19a.html) and [work on CKA bias](https://arxiv.org/abs/2405.01012) | Representation similarity depends on the estimator and data geometry | Use equal 64-dimensional outputs and identical scoring positions. This controls nominal shape, but representations may have different effective ranks. |
| [Trosten et al., representation alignment](https://openaccess.thecvf.com/content/CVPR2021/papers/Trosten_Reconsidering_Representation_Alignment_for_Multi-View_Clustering_CVPR_2021_paper.pdf) | Alignment can impair cluster separation | Treat agreement as a hypothesis. The pilot introduces no alignment loss. |

This focused search covered multivariate time-series clustering, unlabeled architecture search, representation similarity and efficient modality selection. It supports a narrow empirical contribution. It does not establish that the combination is unprecedented.

## What the two scores measure

Within one scoring group, let K be the centered Gram matrix of a candidate divided by its Frobenius norm. Let R be the arithmetic mean of the corresponding matrices from both encoder families on the remaining views. The score A is the Frobenius inner product of K and R. By linearity this is exactly the average pairwise linear CKA. Renormalizing R would change the comparison across views.

The clean gain G is A for the LSTM minus A for the MLP. A positive G means the LSTM more closely matches structures shared with other views. This could include identity, motion magnitude or sensor artifacts. View-specific activity cues may be useful even when agreement is low.

The order score D is the clean LSTM score minus its mean after four block permutations. D tests sensitivity of the LSTM alone. It cannot establish that the LSTM uses order more effectively than the MLP. A flattened MLP preserves input positions. Permuting blocks also creates boundaries and changes correspondence with other sensors. A future paired diagnostic could apply identical permutations to both families and report the difference of the two drops. This would still measure relative sensitivity, not clustering utility. Keep the existing pilot unchanged.

## Why an agreement score can be positive by chance

For n windows let P be a uniform permutation of window identities. By symmetry all diagonal elements of the expected permuted K equal trace(K)/n. Since the centered matrix has zero row sums, the expected off-diagonal elements equal minus trace(K)/(n(n-1)). Taking the inner product with centered R gives

    E[ < P K P^T, R > ] = trace(K) trace(R) / (n - 1).

Thus even random correspondence has a positive expected score for nondegenerate centered Gram matrices. Equal output widths do not ensure equal traces after normalization. This is a diagnostic identity for randomizing entire windows. It is not the null distribution of the within-window block shuffle. It also does not justify treating overlapping windows as independent observations.

## Evaluation and claims

For each seed, compute the average ACC of all one-LSTM placements. It is the exact expected score of a uniformly random placement on the trained configurations. If the rule falls back to MLP, the matched policy also uses MLP, giving zero advantage by construction. Report fallback frequency and the unrestricted random-one comparison as well. A second comparison removes the shuffle condition. Use all predeclared seeds, the final epoch and the original fixed baselines.

Record probe plus selected-run seconds. On an MLP fallback, the selection procedure necessarily adds cost to the same MLP run. All-MLP and all-LSTM remain relevant even if placement beats random. Training every control is additional experimental work. A static placement that recurs on every seed needs a fixed-placement control on fresh data before claiming adaptivity.

HAR and PAMAP2 are development datasets. Their baseline scores helped motivate this question. Seed variation does not establish generalization to new people or datasets. No supervised scores enter the placement function. Activities still inform parts of benchmark construction and the number of clusters used in evaluation.

## HAR development check, 30 December 2026

[Recorded scores and conditional probabilities](har_shuffle_audit.json) come from the Linux development environment, Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.3.5, one PyTorch thread. Each row uses 1,000 HAR training windows, one reconstruction epoch per family on 640 positions, and two scoring groups of 180. No final models were trained for this diagnostic. These are not Mac baseline or pilot clustering results.

| Seed | Original rule | Without the order check | Same decision under resampling |
|---|---|---|---|
| 42 | All MLP | LSTM on body acceleration | 68.75% |
| 43 | LSTM on body gyroscope | LSTM on body acceleration | 76.56% |
| 44 | All MLP | LSTM on body acceleration | 73.05% |

For each view and scoring group, enumerate all 256 ordered ways of resampling four drops with replacement from its four observed drops. Count the proportion whose mean is positive. Multiply the two proportions per eligible view under independent resampling across groups. In priority order, the probability of choosing a view equals its eligibility probability times the probability that all higher-ranked views fail. The remaining probability belongs to all MLP. This is exact under the stated empirical resampling scheme. Four observed drops give limited support. The percentages do not estimate reproducibility on new subjects, fresh permutations or new training runs.

For body acceleration, the clean advantage was positive in all six groups. The order score changed sign between groups for every seed, excluding this view every time. The clean-only rule always chose the same location. Test its clustering utility against the other locations. Neither rule yet demonstrates an advantage over fixed placement.

Reproduce from the repository root with one seed per invocation. Use 43 and 44 separately after 42. A saved routing file can replace the probe via --routing if it belongs to that HAR seed.

```sh
OPENBLAS_NUM_THREADS=1 python temporal_scmvc/audit_mlp_lstm.py --seed 42
```
