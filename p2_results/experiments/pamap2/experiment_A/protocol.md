# PAMAP2 Experiment A: Controlled HR Preprocessing Comparison

## Objective
Compare original zero-filled heart-rate preprocessing against
experimental HR interpolation with a maximum interpolation gap of 0.25 seconds.

## Experimental conditions
1. baseline: Original zero-filled HR preprocessing.
2. interp025: HR interpolation with maximum gap of 0.25 seconds.

## Dataset configuration
- Dataset: PAMAP2
- Window size: 50
- Stride: 25
- Maximum sampled windows: 1000
- Views: 4
- View dimensions: [1, 17, 17, 17]
- Classes: 12
- Subjects: 101-109

## Training configuration
- Batch size: 64
- Learning rate: 0.0003
- Weight decay: 0.00001
- Pretraining epochs: 20
- Contrastive epochs: 20
- Feature dimension: 64
- High feature dimension: 20
- Temperature: 1.0
- Seeds: 42, 43, 44, 45, 46
- Device: CPU

## Evaluation protocol
- Final epoch (epoch 20) is the primary reported result.
- ACC, NMI, ARI and PUR are reported.
- Intermediate metrics were monitored but not used for checkpoint selection.
- No label-dependent metric was used for model selection or hyperparameter tuning.
- Report mean and sample standard deviation across five seeds.
- Compare conditions using paired seeds.

## HR interpolation
- Maximum interpolation gap: 0.25 seconds.
- No extrapolation.
- No interpolation across recording discontinuities or activity transitions.
- Genuine HR observations are preserved.
- Remaining missing values follow the experimental loader's zero-fill convention.

## Results
See [results.csv](results.csv). The table shows final-epoch means and sample standard deviations across seeds 42–46. Differences are means of the within-seed changes from baseline to interpolation.

| Metric | Baseline | interp025 | Difference |
|---|---:|---:|---:|
| ACC | 0.38440 ± 0.01864 | 0.40400 ± 0.02118 | +0.01960 |
| NMI | 0.34412 ± 0.00460 | 0.39318 ± 0.00683 | +0.04906 |
| ARI | 0.23084 ± 0.01336 | 0.25458 ± 0.01472 | +0.02374 |
| PUR | 0.42180 ± 0.00944 | 0.43860 ± 0.01937 | +0.01680 |

## Implementation evidence
The inspected controlled trainer (`train_pamap2_controlled.py`) uses stratified sampling in both loader calls and constructs `NetworkTemporal`. Its default budget of 20 pretraining and 20 contrastive epochs matches Experiment A. The separate interpolation trainer also specifies stratified sampling and constructs `NetworkTemporal`.

The Experiment A CSV records seed IDs and budgets. It does not record the trainer revision, sampling strategy or model class for each run. Pairing in the table means matched seeds. Exact window-level pairing remains unverified for Experiment A.

## Checkpoint note
Seed-specific checkpoint naming was introduced after the earlier runs.
The original seed 42 and 43 model states were overwritten.
The fixed-name checkpoints for seed 44 remain, and seed-specific
checkpoints for seeds 45 and 46 were saved.
The metrics CSV and sampled-window index files preserve the recorded
experimental results and sampling information.

## Interpretation
This is a preliminary five-seed experiment on PAMAP2.
It does not establish statistical significance or generalization
to other datasets.
