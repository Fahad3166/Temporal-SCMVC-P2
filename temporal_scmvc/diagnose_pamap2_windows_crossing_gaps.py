
import os
import numpy as np

from dataloader_pamap_temporal import _default_pamap2_path

data_path = _default_pamap2_path()
files = sorted(f for f in os.listdir(data_path) if f.endswith(".dat"))

WINDOW_SIZE = 50
STRIDE = 25
GAP_THRESHOLD = 0.015

total_candidates = 0
total_label_valid = 0
total_gap_affected = 0
total_clean_windows = 0

print("========== WINDOW GAP ANALYSIS ==========")

for filename in files:
    data = np.loadtxt(os.path.join(data_path, filename))

    timestamps = data[:, 0]
    activity = data[:, 1]

    # Same filtering as the current loader
    active_mask = activity != 0
    timestamps = timestamps[active_mask]
    labels = activity[active_mask]

    candidates = 0
    label_valid = 0
    gap_affected = 0
    clean_windows = 0

    for start in range(
        0, len(timestamps) - WINDOW_SIZE + 1, STRIDE
    ):
        end = start + WINDOW_SIZE

        candidates += 1

        # Same label-consistency condition as current loader
        if not np.all(labels[start:end] == labels[start]):
            continue

        label_valid += 1

        # Check whether this window crosses a large time gap
        time_diffs = np.diff(timestamps[start:end])

        if np.any(time_diffs > GAP_THRESHOLD):
            gap_affected += 1
        else:
            clean_windows += 1

    total_candidates += candidates
    total_label_valid += label_valid
    total_gap_affected += gap_affected
    total_clean_windows += clean_windows

    print(f"\n{filename}")
    print("Candidate windows:", candidates)
    print("Label-valid windows:", label_valid)
    print("Windows crossing gaps:", gap_affected)
    print("Clean windows:", clean_windows)

print("\n========== OVERALL ==========")
print("Candidate windows:", total_candidates)
print("Label-valid windows:", total_label_valid)
print("Windows crossing gaps:", total_gap_affected)
print("Clean windows:", total_clean_windows)

if total_label_valid > 0:
    print(
        "Affected label-valid windows (%):",
        100 * total_gap_affected / total_label_valid
    )
