# P2 Data Audit

**Project:** Temporal SCMVC — P2
**Author:** Fahad Ali Abbasi
**Supervisor:** Yllka Velaj
**Status:** Window overlap and subject coverage checked for all four datasets. Baseline starts verified against subject files for MHEALTH and PAMAP2. The seed 42 baseline views matched the source rows for HAR, MHEALTH and PAMAP2. Physical synchronization across WISDM devices remains unverified.
**Overlap revision:** 26 December 2026

---

## Purpose of this document

This audit responds to the reproducibility and data-integrity checklist
provided by the supervisor before any new modeling work:

1. Save preprocessing indices.
2. Confirm exact sample counts and view synchronization.
3. Check for overlapping windows and subject leakage.
4. Confirm ACC implementation and k-means initialization.
5. Document parameter counts for TCN and LSTM.

Parts A, D and E describe historical runs. Part C distinguishes historical results from the current subject audit. Part B includes the HAR train, MHEALTH, PAMAP2 and four-view WISDM audits for seeds 42–46.

## Part A — Saved preprocessing indices

### A.1 What is saved

For each of the 4 datasets × 3 seeds (0, 1, 2), a `.npz` file is written to
`p2_results/indices/{dataset}_seed{seed}_indices.npz` containing:

| Key | Type | Meaning |
|---|---|---|
| `window_starts` | int64 array | Dataset-specific position. HAR uses a synthetic row offset. See Part B. |
| `subject_ids` | int64 array | Subject identifier for each sampled window |
| `sampled_indices` | int64 array | Positions of the sampled windows in the pre-sampling window pool |
| `window_length` | int | Samples per window |
| `stride` | int | Number of samples the window advances between consecutive windows |
| `extra` | dict | Dataset-specific metadata (view_mode, label_map, resample_hz, etc.) |

These fields identify selections given the same source files, preprocessing and pool order.
re-run a seed and get byte-identical inputs.

### A.2 How each loader was modified

Each of the four temporal loaders (`dataloader_{har,mhealth,pamap,wisdm}_temporal.py`)
was extended to:

1. **Track subject IDs** per window:
   - HAR: read from `subject_{train,test}.txt`.
   - MHEALTH: parsed from the log filename (`mHealth_subjectN.log`).
   - PAMAP2: parsed from the protocol filename (`subject10X.dat`).
   - WISDM: taken from the first column of every raw row (already present).
2. **Record window positions** in loader-specific coordinates.
3. **Preserve subject purity per window** where relevant (MHEALTH, PAMAP2, WISDM):
   no window straddles a subject boundary.
4. **Call `save_window_indices`** once per `(dataset, seed)` after sampling.
5. **Propagate `--seed`** into the loader so different seeds write different files.

A shared helper `temporal_scmvc/save_indices.py` writes the `.npz` files.
`temporal_scmvc/verify_indices.py` prints a compact summary for quick sanity checks.

### A.3 Dataset summary

| Dataset | Raw windows after filtering | Sampled | Sampled % | Subjects in sample | Window length | Stride | Start-position semantics |
|---|---|---|---|---|---|---|---|
| HAR | 7,352 train + 2,947 test | 5,000 | split dependent | 21 sampled | 128 | 64 nominal | synthetic row × 128, not a timestamp |
| MHEALTH | 13,492 | 5,000 | 37.1% | 10 of 10 | 50 | 25 | raw row index in concatenated stream |
| PAMAP2 | 77,506 | 5,000 | 6.4% | 9 of 9 | 50 | 25 | raw row index within each `.dat` file |
| WISDM | 5,755 (post-resample) | 5,000 | 86.9% | 19 of 51+ | 200 | 200 | index on the 20 Hz resampled grid |

**Observations:**

- **WISDM has by far the tightest pool.** Only 5,755 aligned windows exist after
  requiring all three views to have simultaneous coverage; the 5,000-sample cap
  retains nearly all of them. Results on WISDM are therefore the most sensitive
  to the specific `max_files_per_view` setting.
- **PAMAP2 has the largest pool by far** (77,506). The 5,000-sample cap keeps
  ~6% and is comfortably the most oversampled dataset relative to its size.
- **Subject coverage differs by dataset.** MHEALTH and PAMAP2 cover all subjects;
  HAR covers 21/30; WISDM covers 19 subjects because `max_files_per_view=20`
  truncates the alphabetical file list.

### A.4 WISDM resampling in the historical three-view runs

**Problem.** Initial WISDM alignment used `(subject, activity, window_index)`
as the key for cross-view alignment. This implicitly assumed row *i* of
`phone_accel` corresponds to row *i* of `watch_accel`, without checking
timestamps.

Inspection of raw WISDM files revealed:

- Phone and watch timestamps come from **different clock bases** (e.g. phone
  `252207666810782` vs watch `90426708196641` ns).
- Sample intervals are ~50.35 ms (phone) vs ~49.5 ms (watch), i.e. slightly
  different sampling rates.
- Over a 200-sample window, the two streams drift relative to each other.

**Fix.** The WISDM loader now resamples all views onto a **common 20 Hz grid**
per `(subject, activity)`:

1. Zero each view's timestamps by subtracting its first sample time.
2. Convert to seconds.
3. Build a uniform 20 Hz grid from 0 to the shortest view's max time.
4. Linear-interpolate each axis (x, y, z) of every view onto this grid.
5. Extract non-overlapping 200-sample windows (200 × 50 ms = 10 s).

The grid aligns elapsed time relative to each stream’s first reading. A common physical start time has yet to be verified.

**Impact.** Aligned-window pool changed from 5,846 (row-index alignment) to
5,755 (timestamp alignment). WISDM ACC at epoch 1 improved modestly and
consistently across seeds:

| Seed | Row-index alignment (old) | Timestamp alignment (new) |
|---|---|---|
| 0 | 0.2230 | 0.2346 |
| 1 | 0.2140 | 0.2294 |
| 2 | 0.2140 | 0.2306 |

These historical scores cannot establish whether the sensors started recording simultaneously.

---

### A.5 Checking sampled views against source rows

We drew 5,000 windows without replacement from each baseline pool with seed 42. For HAR train we stacked the same rows from all nine signal files. For MHEALTH we counted starts across the concatenated activity-filtered rows. For PAMAP2 we restarted the count in each subject file.

The saved sample indices, subject IDs, window starts and labels matched the reconstruction exactly. All 24,510,000 standardized values were finite and agreed with the reference arrays at relative tolerance 1e-5 and absolute tolerance 1e-6. See [counts by dataset](experiments/view_pairing.csv).

This checks whether the loaders preserve source row correspondence for this draw. It does not test physical sensor timing, other seeds or the interpolated PAMAP2 condition. The [WISDM timing audit](experiments/wisdm_timing.md) covers the separate phone and watch streams.

To reproduce from the repository root, run

```bash
python temporal_scmvc/verify_view_pairing.py > /tmp/view_pairing.csv &&
diff -u docs/experiments/view_pairing.csv /tmp/view_pairing.csv
```

## Part B — Window overlap

### B.1 Nominal overlap and recorded positions

The [HAR source](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) describes 128 readings per window and 50% overlap. The loader stores row number times 128 as a synthetic offset. The legacy verify_overlap.py uses the stored stride and pools starts across streams. Its HAR value of 0% is an artifact of that encoding. Do not infer raw timing from these offsets.

MHEALTH and PAMAP2 advance 25 rows for a 50-row window in filtered data. WISDM advances 200 rows per 200-row window within each subject/activity grid. These are construction settings. The fraction of selected windows with a matching neighbor requires a separate measurement.

### B.2 HAR train sample audit

Compare the last 64 readings of each original row with the first 64 of its immediate successor across all nine channels within the same subject. Require every value to match under NumPy isclose (rtol 1e-5, atol 1e-8). Keep a pair only when both rows survive random sampling without replacement. Count each endpoint once even when both neighbors match. Neither sampling nor matching requires activity labels.

The local run found 6,752 pairs among 7,352 training rows. Each of five 5,000-row samples covered 21 subjects. Across seeds 42–46, the mean number of retained pairs was 3,119.4. The mean fraction of windows with at least one match was 85.96% (sample SD 0.63 percentage points, range 85.38–86.84%).

[Per-seed counts from the local run](experiments/har_overlap.csv). Reproduce from the repository root with the UCI HAR files installed.

```bash
python temporal_scmvc/verify_har_overlap.py > /tmp/har_overlap.csv && diff -u docs/experiments/har_overlap.csv /tmp/har_overlap.csv
```

This diagnostic only detects matching halves in consecutive source rows. Signal agreement alone cannot establish raw timestamps. Shared readings can induce dependence within the sample. This statistic does not estimate effective sample size or establish leakage between splits.

### B.3 MHEALTH and PAMAP2

We sampled 5,000 windows without replacement from each baseline pool for seeds 42–46. Within each subject, we sorted the selected starts and counted pairs separated by 25 rows. Each pair shares 25 of its 50 filtered rows. A window with two overlapping neighbors contributes once to the affected count.

| Dataset | Pool size | Pairs in full pool | Fraction sampled | Affected windows, mean ± sample SD |
|---|---:|---:|---:|---:|
| MHEALTH | 13,492 | 13,372 | 37.06% | 59.60% ± 1.10 pp |
| PAMAP2 | 77,506 | 77,399 | 6.45% | 12.07% ± 0.57 pp |

Every window in each full pool had a neighbor. The smaller sampling fraction on PAMAP2 makes it less likely that both members of a pair survive. All samples represented all ten MHEALTH subjects or all nine PAMAP2 subjects. These offsets refer to rows after activity-zero filtering. They cannot establish uninterrupted time within a window.

[Full pools and per-seed counts](experiments/sampled_overlap.csv) come from the local loader audit. To check them from the repository root, run

```bash
python temporal_scmvc/verify_sampled_overlap.py > /tmp/sampled_overlap.csv && diff -u docs/experiments/sampled_overlap.csv /tmp/sampled_overlap.csv
```

### B.4 Four-view WISDM

The local run used 20 files per view for the phone and watch accelerometers and gyroscopes. The loader produced 5,734 windows across 19 subjects and 18 activities. Each view has 200 time steps and three axes per window. The earlier 5,755-window pool in Part A used three views.

Start positions reset for each subject and activity. Within each group we counted intersecting intervals of 200 resampled positions, treating adjacent intervals as disjoint. We found zero overlapping pairs in the full pool and in each random sample of 5,000 windows (seeds 42–46). Every sample retained all 19 subjects. This check covers resampled positions only. It cannot verify cross-device timing or exclude reuse of raw interpolation endpoints.

[Full pool and per-seed counts](experiments/wisdm_overlap.csv) can be checked from the repository root.

```bash
python temporal_scmvc/verify_wisdm_overlap.py > /tmp/wisdm_overlap.csv && diff -u docs/experiments/wisdm_overlap.csv /tmp/wisdm_overlap.csv
```

---

## Part C — Subject coverage and split integrity

### Controlled runs (seeds 42–46)

The [official HAR partitions](experiments/har_subjects.csv) contain 21 training subjects and nine test subjects with no shared IDs. We sampled only the training partition. The current pipeline evaluates clustering on the same pool used for representation learning, so these results do not measure performance on unseen subjects.

Each random sample of 5,000 windows included every subject in its eligible pool. WISDM uses four views and 20 files per view. The table summarizes the [five samples per dataset](experiments/subject_coverage.csv). The minimum is the range of the smallest subject count across seeds. The maximum share and Gini coefficient are means across seeds. Gini measures inequality in window counts, with zero indicating equal counts.

| Dataset | Subjects retained | Minimum windows | Mean maximum share | Mean Gini |
|---|---:|---:|---:|---:|
| HAR train | 21/21 | 173–198 | 5.57% | 0.06039 |
| MHEALTH | 10/10 | 457–467 | 10.60% | 0.02283 |
| PAMAP2 baseline | 9/9 | 10–14 | 14.09% | 0.16472 |
| WISDM | 19/19 | 233–244 | 5.50% | 0.01850 |

PAMAP2 had the highest mean sample Gini. Its eligible pool had a Gini coefficient of 0.16133, compared with a mean of 0.16472 across the five samples. [Subject 109](experiments/pamap2_subject_counts.csv) contributed 254 of 77,506 eligible windows (0.328%). Uniform sampling without replacement gives an expected count of 16.39 per 5,000 windows. The observed counts were 12, 13, 10, 11 and 14 (mean 12). The imbalance was already present after preprocessing. The file-level check below traces this difference back to the original row counts.

```bash
python temporal_scmvc/verify_subject_coverage.py > /tmp/subject_coverage.csv && diff -u docs/experiments/subject_coverage.csv /tmp/subject_coverage.csv
python temporal_scmvc/verify_subject_coverage.py --pamap2-counts > /tmp/pamap2_subject_counts.csv && diff -u docs/experiments/pamap2_subject_counts.csv /tmp/pamap2_subject_counts.csv
```

### Subject boundaries in MHEALTH and PAMAP2

The [per-file counts](experiments/subject_boundaries.csv) come from the baseline loaders. We independently rebuilt eligible 50-row windows with stride 25 within each subject file after removing activity-zero rows. The MHEALTH stride follows the global offset in the concatenated filtered stream. PAMAP2 starts at zero in each file. We compared the full sorted start positions for each subject with the loader metadata.

| Dataset | Files | Source rows | Retained rows | Matching starts | Mismatches |
|---|---:|---:|---:|---:|---:|
| MHEALTH | 10 | 1,215,745 | 343,195 | 13,492 | 0 |
| PAMAP2 baseline | 9 | 2,872,533 | 1,942,872 | 77,506 | 0 |

Subject 109 supplied 8,477 source rows (0.295%), 6,391 retained rows (0.329%) and 254 eligible windows (0.328%). All 254 candidate starts after filtering passed the single-activity check. The small share was already present in the source file. The reason for its size is unknown.

This check covers subject boundaries in filtered rows. It cannot establish continuity in raw time, cross-device synchronization or generalization to new subjects.

```bash
python temporal_scmvc/verify_subject_boundaries.py > /tmp/subject_boundaries.csv && diff -u docs/experiments/subject_boundaries.csv /tmp/subject_boundaries.csv
```

### Historical analysis (seeds 0–2)

### C.1 What "subject leakage" means for clustering

In supervised classification, subject leakage is defined as the same subject appearing
in both training and test sets. In these historical clustering runs, there was no train/test
split — every window participates in the k-means evaluation. The analogous concern
is **subject imbalance**: if a small number of subjects contribute most of the
sampled windows, or if some classes come from only a few subjects, the resulting
clusters may reflect subject identity (personal gait, sensor placement style)
rather than activity identity.

We quantify three things per dataset × seed:

1. **Gini coefficient** of subject window counts. 0 = perfectly balanced; 1 = one
   subject dominates.
2. **Per-class subject coverage** — the number of distinct subjects that contribute
   at least one sampled window for each class.
3. **Top-3 subject share** — combined sample share of the three most frequent
   subjects.

### C.2 Implementation

Script: `temporal_scmvc/verify_subject_leakage.py`.
It reads the saved `.npz` index files and prints, per dataset × seed, the Gini
coefficient, per-class subject coverage, and the top-3 subjects by window count.

### C.3 Results

| Dataset | Gini (seeds 0–2) | max subject share | min subject share | min subjects per class | Verdict |
|---|---|---|---|---|---|
| HAR | 0.055 – 0.064 | 0.058 | 0.039 | 21 / 21 | Balanced |
| MHEALTH | 0.021 – 0.026 | 0.10 | 0.09 | 10 / 10 | Balanced |
| PAMAP2 | 0.160 – 0.174 | 0.15 | 0.002 | 5 – 6 / 9 | **Noticeable imbalance** |
| WISDM | 0.017 – 0.021 | 0.056 | 0.047 | 17 / 19 | Balanced |

### C.4 Discussion

**HAR, MHEALTH, WISDM are well-balanced.** Every sampled activity appears from
essentially all subjects in each dataset. HAR: 21/21 subjects cover every class.
MHEALTH: 10/10. WISDM: minimum 17/19. No subject dominates.

**PAMAP2 shows a genuine imbalance that must be reported.** Three observations:

1. Gini ≈ 0.17, roughly 10× higher than the other datasets.
2. One subject contributes ~15 % of the sample; another contributes only ~0.2 %
   (roughly 10–20 windows out of 5,000).
3. Some activity classes appear from only 5 of 9 subjects.

The likely cause: PAMAP2's Protocol files include activities that not all subjects
performed for the full duration, plus non-uniform session lengths across subjects.
This explanation needs verification against the source recordings and filtered window pools.

**Consequence for results.** PAMAP2 clustering scores (ACC ~0.36–0.40, NMI ~0.29–0.32)
may partially reflect subject-style clustering rather than pure activity clustering.
This must be flagged in the paper's limitations, and future work should consider
subject-balanced stratified sampling.

We do **not** modify the pipeline now, because doing so would invalidate the seeds
and results already produced. Instead, we document the imbalance and treat it as
a known caveat.

**WISDM coverage caveat.** WISDM uses `max_files_per_view=20`, which selects the
first 20 files alphabetically per view. This limits the sample to 19 of the 51+
subjects in the WISDM dataset. The subject balance within those 19 is excellent,
but the paper should note the restricted subject coverage.

### C.5 Reproduce

```bash
conda activate scmvc
cd temporal_scmvc
python verify_subject_leakage.py
```


## Part D — ACC implementation and k-means initialization

### D.1 ACC uses the Hungarian algorithm

`temporal_scmvc/metric.py` implements ACC via
`scipy.optimize.linear_sum_assignment` on a cluster × class confusion matrix.
The final ACC is `sum(matched_counts) / n_samples`. This is the standard
optimal-transport definition used across the deep clustering literature.

Verified by code inspection and by cross-checking the reported ACC of
0.5768 for HAR seed 0 against manual recomputation on the same features
and predictions.

### D.2 Purity and other metrics

- NMI and ARI: `sklearn.metrics.normalized_mutual_info_score` and
  `adjusted_rand_score` with sklearn defaults.
- PUR: standard `sum(max per cluster) / total` computation.
- All metrics are computed on the same `y_pred` from a single k-means run,
  so they are mutually consistent.

### D.3 K-means initialization

K-means is instantiated with:

```python
KMeans(
    n_clusters=class_num,
    init="k-means++",
    n_init=10,
    max_iter=300,
    tol=1e-4,
    algorithm="lloyd",
    random_state=kmeans_seed,
)
```

`class_num` is guaranteed equal to the number of unique true labels by the
loaders (`class_num = len(np.unique(y))` in every loader). `n_init=10` is
explicit, so results are not sensitive to the sklearn default.

### D.4 Bug found: missing kmeans_seed propagation

During the audit, we found that only 2 of 5 training scripts
(`train_temporal_tcn.py`, `train_temporal_lstm.py`, `train_temporal_mlp.py`)
propagated `kmeans_seed=args.seed` into `valid()`. The other three
(`train_mhealth_temporal.py`, `train_pamap_temporal.py`,
`train_wisdm_temporal.py`) used the default `kmeans_seed=42` regardless
of `--seed`.

**Effect:** for MHEALTH, PAMAP2, and WISDM, seed variance was understated —
different `--seed` values produced different model parameters, but
k-means started from the same initial state.

**Fix:** all five scripts now explicitly pass `kmeans_seed=args.seed` and
`kmeans_n_init=10`. All MHEALTH, PAMAP2, and WISDM results were regenerated.

**Impact on reported values:** ACC shifted by 0.002–0.022 per dataset.
MHEALTH and WISDM variance estimates widened, which is more accurate.

### D.5 Determinism verified

Two identical-seed runs of HAR TCN (`--seed 0`, 1 pretrain epoch + 1 contrastive epoch)
produced byte-identical logs (diff exit code 0), including the full loss curve
and final ACC/NMI/ARI/PUR. This confirms that seed propagation, torch
determinism on MPS, and k-means initialization are all working as intended.

### D.6 Generalized runner

At commit `baeada2`, ACC matched exhaustive one-to-one assignment for 160 synthetic cases, including noncontiguous IDs and unequal class and cluster counts. The implementation remaps both arrays before constructing the count matrix.

The [evaluation audit](experiments/evaluation_audit.csv) used scikit-learn 1.6.1 and PyTorch 2.8.0. With 18 fixed examples and three classes, ACC fell from 1 to 1/3. Both the reported result and the saved checkpoint came from epoch 2 in all ten runs. The two runs per seed gave identical assignments. Training steps were simulated, so this test isolates evaluation and checkpoint selection.

A separate injected failure returned four zeros in that version. The revised evaluator propagates fitting and scoring exceptions and rejects nonfinite inputs and scores. The CSV records successful checks from the original run. At commit `970e3f6`, the Mac rerun with the same package versions reproduced the archived CSV byte for byte. The regression checks confirmed that injected fitting and scoring exceptions reached the caller. The evaluator also rejected identical embeddings, nonfinite features and nonfinite scores. These tests use synthetic data and do not establish training reproducibility.

```bash
python temporal_scmvc/verify_evaluation.py > /tmp/evaluation_checked.csv &&
diff -u docs/experiments/evaluation_audit.csv /tmp/evaluation_checked.csv
```

## Part E — Parameter counts

### E.1 Method

Parameter counts were obtained by instantiating each model with the same
`dims`, `feature_dim=128`, and `high_feature_dim=64` settings used in the
controlled experiments, then summing `p.numel()` over all parameters (see
the `print(f"parameters     : {sum(p.numel() for p in model.parameters())}")`
call in each training script). No training is required; only instantiation.

### E.2 Results

Total trainable parameters per (dataset, architecture):

| Dataset | MLP (flattened SCMVC) | TCN-SCMVC | LSTM-SCMVC |
|---|---:|---:|---:|
| HAR | 10,330,800 | 4,582,336 | 1,492,480 |
| MHEALTH | 10,328,798 | 4,588,990 | 1,499,134 |
| PAMAP2 | 14,831,144 | 6,386,856 | 2,267,048 |
| WISDM | 14,630,944 | 6,314,976 | 2,195,168 |

### E.3 Interpretation

Three observations:

1. **The MLP baseline is not parameter-starved.** With 10–15M parameters,
   the flattened SCMVC architecture has the highest capacity of the three
   methods. It is a competitive baseline, not a weak one.

2. **Temporal encoders operate with substantially fewer parameters.** TCN
   uses ~4.6–6.4M and LSTM uses ~1.5–2.3M, i.e. **2–7× fewer parameters**
   than MLP. Therefore, when temporal encoders outperform MLP (e.g. LSTM
   on HAR and MHEALTH), the improvement cannot be attributed to increased
   model capacity.

3. **Parameter counts vary slightly across datasets because view dimensions
   differ.** MLP counts depend on `sum(flattened_dim_v)` per dataset; TCN
   and LSTM counts depend on the per-view input feature dimensions. The
   variation across datasets is expected and reflects only the difference
   in input dimensionality, not architectural changes.

### E.4 Reproduce

```bash
conda activate scmvc
cd temporal_scmvc
for ds in har mhealth pamap2 wisdm; do
  for method in mlp tcn lstm; do
    echo "=== $ds $method ==="
    python train_temporal_$method.py --dataset $ds --max_samples 5000 --seed 0 --pre_epochs 0 --con_epochs 0 --no_save 2>&1 | grep -iE "parameters|dims"
  done
done
```

(For WISDM, add `--wisdm_max_files_per_view 20` to match the controlled runs.)

---

## Repository artifacts referenced in this audit

```
p2_results/indices/                       # 12 .npz files (4 datasets × 3 seeds)
temporal_scmvc/save_indices.py            # writer
temporal_scmvc/verify_indices.py          # reader/summary
temporal_scmvc/verify_overlap.py          # overlap checker
temporal_scmvc/dataloader_har_temporal.py
temporal_scmvc/dataloader_mhealth_temporal.py
temporal_scmvc/dataloader_pamap_temporal.py
temporal_scmvc/dataloader_wisdm_temporal.py
```

Reproduce the audit:

```bash
conda activate scmvc
cd temporal_scmvc
python verify_indices.py
python verify_overlap.py
```