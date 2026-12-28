
import os
import numpy as np

from dataloader_pamap_temporal import _default_pamap2_path

data_path = _default_pamap2_path()
files = sorted(f for f in os.listdir(data_path) if f.endswith(".dat"))

all_active_gaps = []
all_hr_gaps = []

print("========== PAMAP2 TEMPORAL GAP ANALYSIS ==========")

for filename in files:
    data = np.loadtxt(os.path.join(data_path, filename))

    timestamps = data[:, 0]
    activity = data[:, 1]
    hr = data[:, 2]

    # Same activity filtering as the current loader
    active_mask = activity != 0

    active_timestamps = timestamps[active_mask]
    active_hr = hr[active_mask]

    # Adjacent timestamps after activity-0 removal
    active_gaps = np.diff(active_timestamps)

    # Time between valid HR observations within active rows
    valid_indices = np.where(np.isfinite(active_hr))[0]
    hr_gaps = np.diff(active_timestamps[valid_indices])

    all_active_gaps.extend(active_gaps.tolist())
    all_hr_gaps.extend(hr_gaps.tolist())

    print(f"\n{filename}")

    print("Active timestamp gaps:")
    print("Median:", np.median(active_gaps))
    print("Maximum:", np.max(active_gaps))
    print("Gaps > 0.015 s:", np.sum(active_gaps > 0.015))
    print("Gaps > 0.2 s:", np.sum(active_gaps > 0.2))
    print("Gaps > 1.0 s:", np.sum(active_gaps > 1.0))

    print("Valid HR observation gaps:")
    print("Median:", np.median(hr_gaps))
    print("Maximum:", np.max(hr_gaps))
    print("Gaps > 0.15 s:", np.sum(hr_gaps > 0.15))
    print("Gaps > 0.2 s:", np.sum(hr_gaps > 0.2))
    print("Gaps > 0.5 s:", np.sum(hr_gaps > 0.5))


# Aggregate results
all_active_gaps = np.asarray(all_active_gaps)
all_hr_gaps = np.asarray(all_hr_gaps)

print("\n========== OVERALL RESULTS ==========")

print("\nActive timestamp gaps:")
print("Median:", np.median(all_active_gaps))
print("Maximum:", np.max(all_active_gaps))
print("Percentiles:",
      np.percentile(all_active_gaps, [50, 90, 95, 99]))

print("Gaps > 0.015 s:", np.sum(all_active_gaps > 0.015))
print("Gaps > 0.2 s:", np.sum(all_active_gaps > 0.2))
print("Gaps > 1.0 s:", np.sum(all_active_gaps > 1.0))

print("\nValid HR observation gaps:")
print("Median:", np.median(all_hr_gaps))
print("Maximum:", np.max(all_hr_gaps))
print("Percentiles:",
      np.percentile(all_hr_gaps, [50, 90, 95, 99]))

print("Gaps > 0.15 s:", np.sum(all_hr_gaps > 0.15))
print("Gaps > 0.2 s:", np.sum(all_hr_gaps > 0.2))
print("Gaps > 0.5 s:", np.sum(all_hr_gaps > 0.5))
