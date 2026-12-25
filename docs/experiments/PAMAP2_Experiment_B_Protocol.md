# PAMAP2 Experiment B — Reproducibility Protocol

- **Project:** Temporal-SCMVC
- **Experiment:** PAMAP2 heart-rate preprocessing comparison
- **Status:** Completed; results and paired sampling verified
- **Protocol version:** 1.2
- **Conditions:** Original HR preprocessing (`baseline`) vs bounded HR interpolation (`interp025`)

## 1. Research question

Does bounded interpolation of missing heart-rate (HR) observations improve multi-view time-series clustering performance when the sampled windows, subjects, labels, model architecture, training budget, and evaluation procedure are held constant?

This experiment evaluates the effect of an HR preprocessing change within the Temporal-SCMVC pipeline. It does not, by itself, establish generalization to other datasets.

## 2. Dataset and window configuration

- Dataset: PAMAP2 Protocol data
- Subjects: 101–109
- Activity label 0: removed
- Window length: 50 time steps
- Window stride: 25 time steps
- Sample count: 5,000 windows per seed
- Number of views: 4
- View dimensions: HR = 1; hand IMU = 17; chest IMU = 17; ankle IMU = 17
- Total input dimensions: 52
- Number of activity classes: 12
- Class labels: 1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24
- Sampling strategy: stratified
- Random seeds: 42, 43, 44, 45, 46

## 3. Experimental conditions

### 3.1 Baseline

The baseline condition uses the original PAMAP2 HR preprocessing, in which missing HR values are represented by zero.

### 3.2 interp025

The interpolation condition applies bounded HR interpolation with a maximum permitted gap of 0.25 seconds.

Preprocessing constraints:

- Genuine observed HR values are preserved.
- Only bounded missing intervals within the permitted gap are interpolated.
- No extrapolation is performed.
- Interpolation does not cross recording discontinuities.
- Interpolation does not cross activity transitions.
- Missing values that cannot be safely interpolated remain missing and follow the existing downstream handling.

Recorded interpolation diagnostics:

- Genuine HR observations: 177,408
- Interpolated HR values: 1,762,128
- Remaining missing HR values: 3,336
- Maximum interpolation gap: 0.25 seconds

## 4. Paired sampling control

For each seed, baseline and interp025 used the same sampled windows. Separate archives record each condition.

The following arrays were compared using `numpy.array_equal`:

- `window_starts`
- `subject_ids`
- `sampled_indices`
- `labels`

**Verification outcome:** all four arrays were identical for every seed from 42 to 46.

This establishes paired sampling across the two preprocessing conditions: each condition uses the same selected windows, subject assignments, source indices, and labels for a given seed.

Index files:

- Baseline: `p2_results/indices/pamap2_n5000_seed{seed}_indices.npz`
- interp025: `p2_results/indices/pamap2_hr_interp025_n5000_seed{seed}_indices.npz`

## 5. Model and training configuration

The inspected script `temporal_scmvc/train_pamap2_controlled.py` constructs `NetworkTemporal` for both conditions and explicitly requests stratified sampling. In the model definition at commit `4424484`, this class uses `TemporalEncoder`. The all-TCN routed baseline uses a separate implementation, `NetworkTemporalRouted` with `TCNEncoder`. Keep the two evaluations separate.

The recorded Experiment B budget of 30 and 50 epochs overrides the controlled trainer defaults of 20 and 20. The results CSV documents the actual budget. The inspected source identifies the implementation but does not pin the original revision for each run.

| Parameter | Value |
|---|---:|
| Batch size | 64 |
| Pretraining epochs | 30 |
| Contrastive epochs | 50 |
| Learning rate | 0.0003 |
| Weight decay | 0.00001 |
| Feature dimension | 64 |
| High-level feature dimension | 20 |
| Contrastive temperature | 1.0 |
| Optimizer | Adam |
| DataLoader shuffle | True |
| Drop last incomplete batch | True |
| Gradient clipping | Maximum norm 5 |
| Device used | CPU |

The learning rate is multiplied by 0.3 after the pretraining phase, following the controlled PAMAP2 training procedure.

The training run uses 78 complete batches per epoch (5,000 samples, batch size 64, with the incomplete batch dropped).

## 6. Evaluation and checkpoint policy

- Pretraining uses a fixed budget of 30 epochs.
- Contrastive training uses a fixed budget of 50 epochs.
- Clustering metrics are evaluated during contrastive training for monitoring and reporting.
- Evaluation uses the learned high-level representation (`eval_h=True`).
- KMeans uses the experiment seed as its random state and `n_init=10`.
- The final epoch checkpoint is saved.

**No label-dependent metric is used for checkpoint selection, hyperparameter selection, early stopping, or training decisions.**

ACC, NMI, ARI, and PUR are reported as evaluation metrics only. The reported experiment result is from the fixed final epoch, not the best-performing epoch.

## 7. Results

Results below are mean ± sample standard deviation across five seeds.

| Metric | Baseline | interp025 |
|---|---:|---:|
| ACC | 0.4235 ± 0.0251 | 0.4706 ± 0.0398 |
| NMI | 0.4155 ± 0.0155 | 0.4559 ± 0.0253 |
| ARI | 0.3089 ± 0.0105 | 0.3440 ± 0.0293 |
| PUR | 0.4550 ± 0.0231 | 0.5002 ± 0.0330 |

Mean paired differences (interp025 minus baseline):

| Metric | Mean paired difference |
|---|---:|
| ACC | +0.0471 |
| NMI | +0.0404 |
| ARI | +0.0351 |
| PUR | +0.0452 |

The paired differences are positive on average across the five seeds. This does not imply that interpolation improves every metric for every seed.

## 8. Result files and reproducibility artifacts

### Experiment summary

Machine-readable results across all five seeds:

`p2_results/experiments/pamap2/experiment_B/results.csv`

### Preprocessing indices

These are the original archive names. The updated pipeline adds configuration identifiers to new index filenames.

Saved baseline and interpolation indices:

`p2_results/indices/`

Filename patterns:

- Baseline: `pamap2_n5000_seed{seed}_indices.npz`
- interp025: `pamap2_hr_interp025_n5000_seed{seed}_indices.npz`

### Training histories

Local seed-42 validation histories from the generalized pipeline are listed separately from the five-seed results:

- `p2_results/histories/pamap2_baseline_seed42.csv`
- `p2_results/histories/pamap2_interp025_seed42.csv`

### Model checkpoints

These paths refer to local model files. The repository excludes model weights.

Controlled Experiment B checkpoints are stored under:

`temporal_scmvc/models/`

Filename pattern:

`pamap_temporal_{condition}_n5000_pre30_con50_seed{seed}_final.pth`

The generalized pipeline's seed-42 validation checkpoints are also stored under `temporal_scmvc/models/`:

- `temporal_pamap2_baseline_n5000_pre30_con50_seed42_final.pth`
- `temporal_pamap2_interp025_n5000_pre30_con50_seed42_final.pth`

### Seed-42 validation with the generalized pipeline

The following commands target the generalized implementation at commit `4424484`. Its temporal architecture uses `NetworkTemporal` with `TemporalEncoder`. These commands explicitly reproduce the historical sampling strategy and training budget. They do not establish equivalence to the original controlled trainer. Run from the repository root in the active `scmvc` environment.

```bash
(
  set -e
  out=$(mktemp -d "$PWD/pamap2-validation.XXXXXX")
  echo "Validation files in $out"
  cd temporal_scmvc
  for condition in baseline interp025; do
    python train_temporal.py --dataset pamap2 --condition "$condition" \
      --architecture temporal --seed 42 --sample_strategy stratified \
      --max_samples 5000 --window_size 50 --stride 25 --batch_size 64 \
      --pre_epochs 30 --con_epochs 50 --learning_rate 0.0003 \
      --weight_decay 0.00001 --feature_dim 64 --high_feature_dim 20 \
      --temperature 1.0 --hr_max_gap 0.25 --recording_gap 0.015 \
      --output_dir "$out/$condition" --checkpoint_dir "$out/$condition/checkpoints"
  done
)
```

These commands create a fresh validation directory. The five-seed results above belong to the historical controlled runs.

## 9. Interpretation and limitations

The five-seed results provide empirical evidence that bounded HR interpolation is beneficial on average for the evaluated PAMAP2 configuration.

Important limitations:

1. This experiment evaluates one dataset and one model configuration.
2. Five random seeds provide an initial estimate of variability, not definitive statistical evidence.
3. No statistical significance test is claimed in this protocol.
4. The result does not establish that the preprocessing strategy generalizes to other datasets or sensor modalities.
5. The experiment evaluates a preprocessing intervention within Temporal-SCMVC; it does not independently establish a new general-purpose clustering architecture.

## 10. Follow-up work

- Reproduce and document the generalized pipeline results.
- Evaluate the temporal architecture across HAR, MHEALTH, PAMAP2, and WISDM.
- Compare relevant encoder baselines under controlled training and evaluation protocols.
- Investigate whether signal characteristics can guide per-view temporal encoder selection.
- Establish novelty through related-work comparison and cross-dataset evaluation.
- Report all seeds, mean ± standard deviation, paired differences, and appropriate statistical analyses.
