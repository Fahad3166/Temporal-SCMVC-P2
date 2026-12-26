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
