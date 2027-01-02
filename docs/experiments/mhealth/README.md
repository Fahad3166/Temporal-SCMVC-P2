# MHEALTH controlled baselines

All 15 runs passed the local verification on the Mac at revision `a2dee85`. Total reported runtime was 12.43 hours. To run one seed from the repository root at that revision, use `python temporal_scmvc/run_baselines.py full --dataset mhealth --seed 42 --threads 1`. Run seeds 43–46 separately. Use a fresh output root for independent repeats. See the [protocol](../controlled_baselines.md).

For each seed the three models shared a draw of 5,000 windows from 13,492. The local checks reproduced the random draw without replacement and compared window starts, subjects and labels across models. Each sample covered ten participants and twelve classes. Checks also confirmed nonempty artifacts, 50 evaluation rows and agreement between the final record and epoch 50. Checkpoints, histories and index archives remain local.

The [scores](results.csv) are rounded to four decimals. The [paper table](mhealth_controlled.tex) and paired summaries use the statistics reported from unrounded local records. Recomputing from the CSV can change the last decimal.

## Paired differences

Each cell gives the mean within-seed difference, sample standard deviation and number of strict wins for the first encoder.

| Difference | ACC | NMI | ARI | Purity |
|---|---|---|---|---|
| TCN − MLP | −0.0121 ± 0.0363 (3/5) | −0.0001 ± 0.0389 (3/5) | +0.0080 ± 0.0344 (3/5) | −0.0147 ± 0.0325 (3/5) |
| LSTM − MLP | +0.1001 ± 0.0183 (5/5) | +0.1220 ± 0.0250 (5/5) | +0.1218 ± 0.0263 (5/5) | +0.0926 ± 0.0244 (5/5) |
| LSTM − TCN | +0.1122 ± 0.0362 (5/5) | +0.1222 ± 0.0231 (5/5) | +0.1137 ± 0.0293 (5/5) | +0.1072 ± 0.0168 (5/5) |

The LSTM led on every metric in every draw. Window overlap and shared participants limit interpretation. Seeds vary the draw, initialization and clustering together. These scores describe transductive clustering on MHEALTH.
