# Controlled SCMVC encoder comparison

The primary comparison varies the encoder while retaining the repository's original SCMVC decoders, common projection and fusion module. The routed prototype and earlier PAMAP2 interpolation experiments are separate.

## Checks before training

At a31cf28 the integrated models reproduced all 12 rows of [the parameter table](baseline_models.csv). On CPU, the three HAR models shared one 64-window random draw (seed 42, train split, grouped views). Each completed four batches of 16 in each phase without skips. The script checked the final epoch and separate nonempty histories and checkpoints in a temporary directory. The [batch counts](baseline_training.csv) record this check. The temporary model files were discarded. These runs do not rank the encoders.

Run the following checks from the repository root. The last check uses 129 windows so that evaluation has a final batch of one. It compares all 129 fused embeddings entering a single clustering fit against a full forward pass at relative tolerance 1e-4 and absolute tolerance 1e-5. Its second fit is only a reference check.

```bash
python temporal_scmvc/verify_evaluation.py
python temporal_scmvc/check_baseline_datasets.py
```

## Planned runs

Use all combinations of the four rows below, encoders mlp, tcn and lstm, and seeds 42 through 46. This gives 60 runs. Each dataset and seed defines a paired comparison.

| Dataset | Pool | Views (channels) | Window | Selection |
|---|---:|---|---:|---|
| HAR | 7,352 | 3, 3, 3 | 128 | Official train rows, grouped signals |
| MHEALTH | 13,492 | 8, 8, 7 | 50 | Stride 25 on filtered rows |
| PAMAP2 | 77,506 | 1, 17, 17, 17 | 50 | Baseline HR, stride 25 |
| WISDM | 5,734 | 3, 3, 3, 3 | 200 | Set wisdm_max_files_per_view to 20, stride 200 on the relative grid |

Sample 5,000 windows uniformly without replacement. Share the output index directory within each dataset and seed. Require identical indices and view order across the three models. Record subject coverage, classes present and the actual sample count. WISDM matching uses subject, activity and relative window position. Device simultaneity remains unverified. Activity annotations enter pool construction. The evaluation uses the observed class count for K.

Use the same run seed for initialization, sampling and clustering. A separate generator seeded with the same value controls batch order. Latent and common dimensions are 64 and 20. Use Adam with weight decay 1e-5 and learning rate 0.0003 for 30 reconstruction epochs, then 0.00009 for 50 joint epochs with temperature 1.0. Batch size 64 with drop_last gives 78 updates per epoch, 4,992 windows per shuffled epoch and 6,240 updates per run. Flag any skipped update or invalid evaluation and investigate before aggregation. Keep failed attempts and record any reruns.

Evaluate all 5,000 windows in order, including the final eight. Fit one Lloyd K-means to all fused embeddings per evaluation with k-means++, 10 starts, max_iter 300 and tol 1e-4. Use joint epoch 50 for every model. Archive the command, code revision, package versions, device, logs, sampling archive, history and checkpoint in a fresh run directory. Preserve earlier outputs.

Report ACC, NMI, ARI and purity as mean and sample SD over five seeds per dataset and model. Report within-seed differences from the MLP for both temporal encoders. Keep every seed and avoid selecting epochs or architectures by label scores. Differences reflect encoder design and capacity. These transductive runs do not measure performance on unseen people.

## Integration results and timing

At f7c6f12 all [12 dataset and encoder checks](baseline_datasets.csv) passed on CPU. The 48 updates completed without skips. The largest absolute feature difference was 5.364418029785156e-07. The two sets of printed scores agreed to four decimal places in all cases. These checks cover 129 windows per dataset with seed 42.

Run `python temporal_scmvc/run_baselines.py plan` to print the 60 configurations without training. Use `python temporal_scmvc/run_baselines.py time --dataset har` for the first timing check, then omit the dataset filter to cover all four datasets. Timing uses 5,000 windows, seed 42, one epoch per phase and one PyTorch CPU thread. Estimate each model's five-seed runtime as five times the measured wall time plus five times the cost of 29 additional pretraining and 49 additional joint epochs. Joint time includes evaluation. Warm-up, file caching and sustained CPU load can change these projections.

The separate `full` mode runs the planned budgets. Outputs go under `p2_results/controlled_v1/<mode>/<dataset>/<seed>/<model>`. The three model directories link to a shared index directory for the seed. Repeat a command to skip completed runs with matching settings, revision and nonempty output files. Inspect run.log before moving any incomplete run aside. Use a fresh --root for a new experiment series. Keep the same code revision and data throughout a series.
