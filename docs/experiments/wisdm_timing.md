# WISDM timing audit

The local run at commit aefe62b selected 20 files per view. All 337 common subject/activity groups contributed windows, covering 19 subjects and 5,734 four-view windows. The CSV had 1,348 data rows. Each group appears once per view.

| View | Source groups | Median group step (ms) | Groups with gaps >100 ms | Largest gap (ms) |
|---|---:|---:|---:|---:|
| Phone accelerometer | 337 | 50.354 | 3 | 140.99 |
| Phone gyroscope | 337 | 50.354 | 1 | 100.71 |
| Watch accelerometer | 340 | 49.926 | 26 | 409.03 |
| Watch gyroscope | 340 | 49.926 | 24 | 409.03 |

Timing summaries cover the 337 common groups. No duplicates or timestamp reversals were reported within those groups. Counts of groups with gaps can overlap across sensors. The 100 ms cutoff is descriptive. It does not exclude any data. Integer and floating-point grids produced identical counts of complete 200-point windows in every group.

| Absolute difference in first accelerometer and gyroscope timestamps (ms) | Median | 95th percentile | Maximum |
|---|---:|---:|---:|
| Phone | 151.062 | 388.519 | 1397.614 |
| Watch | 49.500 | 49.500 | 429.135 |

The spread in recording durations across the four views had a median of 0.201 s, a 95th percentile of 0.403 s and a maximum of 1.381 s. Duration spread does not measure alignment.

The loader subtracts each stream's first timestamp independently. Assuming a shared clock within each device, this removes relative sensor start offsets. For subject 1600, activity A, the phone gyroscope starts 251.77002 ms later and the watch gyroscope 49.5 ms later than their respective accelerometers. Both approaches yield 17 windows for this group.

## Reproduction

Run from the repository root. Each script writes CSV to standard output and a summary to standard error.

```bash
python temporal_scmvc/audit_wisdm_timing.py > wisdm_timing.csv
python temporal_scmvc/compare_wisdm_starts.py wisdm_timing.csv > wisdm_starts.csv
```

The second command estimates how many complete windows fit if each device uses the later sensor start and earlier sensor end. It counts grid points including the first point and retains the smaller of the two device counts. It uses integer nanoseconds for both counts. It does not resample signals or change the training data. This estimate assumes interpolation across internal gaps. Phone and watch clocks remain separate, so simultaneous physical recording across devices is unverified.

## Within-device start offsets

Across 337 groups, the phone gyroscope started later than its accelerometer in 282 groups, earlier in two and at the same timestamp in 53. The corresponding watch counts were 242, zero and 95.

| Absolute start difference | Phone groups | Original windows in those groups | Watch groups | Original windows in those groups |
|---|---:|---:|---:|---:|
| ≥50 ms | 269 | 4,574 | 3 | 51 |
| ≥100 ms | 251 | 4,268 | 2 | 34 |
| ≥250 ms | 86 | 1,462 | 2 | 34 |
| ≥500 ms | 7 | 119 | 0 | 0 |
| ≥1,000 ms | 4 | 68 | 0 | 0 |

Thresholds are cumulative. A phone offset of at least 100 ms occurred in groups containing 74.43% of the original windows. These counts describe the groups, not measured changes in signal values.

Using a common start within each device would retain 5,733 of 5,734 windows by duration. One group loses one window. The estimate assumes comparable timestamps within each device and separate time origins for the phone and watch.

## Signal comparison

Run `python temporal_scmvc/compare_wisdm_windows.py > wisdm_windows.csv` from the repository root. This diagnostic uses the same four views and 20 files per view. It compares corresponding window indices within each subject and activity before standardization. A window counts once if any axis in any view differs beyond NumPy isclose tolerances (rtol 1e-5, atol 1e-8). This measures the presence of a change, not its magnitude. Per-view counts can overlap. The gap count covers paired windows with at least one interpolated point strictly inside a gap longer than 100 ms. Neither check verifies cross-device timing.

### Four-view comparison at 897c3c8

The local signal comparison covered 337 groups and confirmed the count estimate. Subject 1601, activity M, went from 18 to 17 windows. The remaining 336 groups retained their counts. Of 5,734 original windows, 5,733 had a counterpart.

| Measurement | Windows | Share of 5,733 |
|---|---:|---:|
| Phone accelerometer changed | 4,796 | 83.66% |
| Phone gyroscope changed | 34 | 0.59% |
| Watch accelerometer changed | 4,114 | 71.76% |
| Watch gyroscope changed | 0 | 0.00% |
| Any view changed | 4,830 | 84.25% |
| No change detected | 903 | 15.75% |
| Paired window interpolated across a gap over 100 ms | 49 | 0.85% |

The later sensor sets the origin on each device. The watch gyroscope always started at or after the accelerometer, so its grid stayed fixed. The two phone groups where the gyroscope started earlier account for the 34 changed phone gyroscope windows. These are aggregate results from the terminal summary. The training loader is unchanged.

### Timing across devices

Run `python temporal_scmvc/compare_wisdm_intervals.py wisdm_timing.csv` to compare the order and spacing of activity starts within each subject. Each device uses the later of its two sensor starts. For adjacent activities in phone order, subtract the corresponding elapsed time on the watch and report the absolute difference. The 100 ms threshold is descriptive. Constant clock offsets cancel. Clock resets, differing sensor start delays and clock drift can all affect this comparison. Even exact agreement cannot establish simultaneous recording.

### Cross-device interval results

The [per-subject results](wisdm_intervals.csv) cover 337 shared activities across 19 subjects and 318 intervals in phone timestamp order. In 68 intervals (21.38%), the absolute difference between phone and watch elapsed times was at least 100 ms. Activity order agreed for 17 subjects. The three largest subject maxima were:

| Subject | Activity pair | Order across devices | Maximum absolute interval difference |
|---|---|---|---:|
| 1609 | P to D | Different | 37.52 h |
| 1611 | B to D | Same | 67.56 h |
| 1618 | C to A | Different | 186.57 h |

These values compare intervals between activity starts. They do not measure sensor lag inside 10-second windows. Identical order can coexist with large timing differences. The summaries cannot identify clock resets, recording breaks or file ordering as the cause. Retain all subjects during diagnosis.

Run `python temporal_scmvc/audit_wisdm_file_order.py` from the repository root to inspect these pairs before timestamp sorting. The script checks signed elapsed times against each subject's archived maximum and flags backward timestamps across consecutive activity blocks in the same source file. File order alone cannot establish physical recording order.

### Source file order

The [signed intervals](wisdm_file_order.csv) reproduce each subject's largest absolute discrepancy within the rounding of the CSV values. The pair direction follows increasing phone start timestamps. The watch interval uses the same activity pair in that direction.

| Subject | Pair | Phone elapsed (s) | Watch elapsed (s) |
|---|---|---:|---:|
| 1602 | D to E | 299.808 | 233.206 |
| 1609 | P to D | 89,172.339 | −45,915.344 |
| 1611 | B to D | 288,117.863 | 44,913.778 |
| 1618 | C to A | 575,622.190 | −96,032.090 |

The local log recorded 546 negative timestamp steps **between** adjacent activity blocks across 76 subject/view combinations (136 for each phone sensor and 137 for each watch sensor). The earlier reversal count of zero concerned timestamps **within** common subject/activity groups. For the four subjects shown above, all 16 printed block sequences were alphabetical without repeated blocks. For 1609, B appears only in the watch streams and was excluded by the common-group intersection.

File position is unreliable as a chronology check. Neither the negative steps nor the interval differences identify a clock reset, a session break or the lag inside a window. A constant clock offset alone cannot account for different elapsed times. Retain the existing four-view data for comparisons described as matching subject, activity and relative window index. Do not claim physical synchrony. Any within-device alignment experiment should use separate preprocessing identifiers and matched window keys.

```bash
python temporal_scmvc/audit_wisdm_file_order.py > /tmp/wisdm_file_order.csv && diff -u docs/experiments/wisdm_file_order.csv /tmp/wisdm_file_order.csv
```
