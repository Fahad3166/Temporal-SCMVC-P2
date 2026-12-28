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

## Run one seed

The archived HAR runs used revision `7727932` with one PyTorch CPU thread. That runner processed all five seeds. The current runner requires a dataset and seed for full training. It runs MLP, TCN and LSTM in sequence, then exits. The default thread count is one.

From the repository root, preview a single seed without starting training.

```bash
python temporal_scmvc/run_baselines.py plan --dataset mhealth --seed 42 --threads 1
```

For a timing check, use `time` in place of `plan`. This measures one reconstruction epoch and one joint epoch on 5,000 windows. Test 1, 2 and 4 threads separately. Timing results go under `time/threads_<count>/<dataset>/<seed>/<model>`. Use a fresh `--root` for repeat measurements because completed runs are reused. Compare durations and check repeatability before fixing a thread count. Short runs alone cannot establish equivalence over the full training budget.

For the 30 + 50 epoch schedule, use `full` in place of `plan`. Keep the same thread count for all three models and all seeds within a dataset. Run each seed from 42 through 46 separately. Use the same revision, data and settings throughout. The default root is `p2_results/controlled_v1`. Each seed has a shared index directory. Model directories contain the log, history, checkpoint and completion record. The runner refuses to overwrite incomplete or mismatched runs.
