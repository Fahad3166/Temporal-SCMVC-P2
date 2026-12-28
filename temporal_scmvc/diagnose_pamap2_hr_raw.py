
import os
import numpy as np

from dataloader_pamap_temporal import _default_pamap2_path


data_path = _default_pamap2_path()

files = sorted(
    f for f in os.listdir(data_path)
    if f.endswith(".dat")
)

all_hr = []
all_diffs = []

total_rows = 0
total_active_rows = 0
total_nan = 0
total_inf = 0
total_zero = 0

print("PAMAP2 raw HR investigation")
print("Data path:", data_path)

for filename in files:
    file_path = os.path.join(data_path, filename)
    data = np.loadtxt(file_path)

    # Original HR is column 2:
    # column 0 = timestamp, column 1 = activity, column 2 = HR
    activity = data[:, 1]
    hr = data[:, 2].copy()

    total_rows += len(hr)

    # Inspect raw values before any replacement
    nan_count = np.isnan(hr).sum()
    inf_count = np.isinf(hr).sum()
    zero_count = np.sum(hr == 0)

    total_nan += nan_count
    total_inf += inf_count
    total_zero += zero_count

    # Exclude activity 0, matching the existing loader
    active_hr = hr[activity != 0]
    total_active_rows += len(active_hr)

    # Valid raw values only
    valid = active_hr[np.isfinite(active_hr)]

    # Consecutive comparisons where both values are valid
    valid_pairs = (
        np.isfinite(active_hr[:-1])
        & np.isfinite(active_hr[1:])
    )

    differences = np.diff(active_hr)[valid_pairs]

    repeated_fraction = (
        np.mean(differences == 0)
        if len(differences) > 0 else np.nan
    )

    if len(valid) > 0:
        all_hr.append(valid)

    if len(differences) > 0:
        all_diffs.append(differences)

    print(f"\nSubject file: {filename}")
    print("Rows:", len(hr))
    print("Active rows:", len(active_hr))
    print("Raw NaN:", nan_count)
    print("Raw Inf:", inf_count)
    print("Raw zero:", zero_count)

    if len(valid) > 0:
        print("Valid HR min:", np.min(valid))
        print("Valid HR max:", np.max(valid))
        print("Valid HR mean:", np.mean(valid))
        print("Valid HR std:", np.std(valid))

    print("Repeated consecutive fraction:", repeated_fraction)


# --------------------------------------------------
# Aggregate results across subjects
# --------------------------------------------------

print("\n========== AGGREGATE RAW HR RESULTS ==========")

print("Total raw rows:", total_rows)
print("Total active rows:", total_active_rows)
print("Total raw NaN:", total_nan)
print("Total raw Inf:", total_inf)
print("Total raw zero:", total_zero)

if all_hr:
    raw_values = np.concatenate(all_hr)

    print("\nValid raw HR distribution:")
    print("Min:", np.min(raw_values))
    print("Max:", np.max(raw_values))
    print("Mean:", np.mean(raw_values))
    print("Std:", np.std(raw_values))
    print("Median:", np.median(raw_values))
    print("Percentiles:",
          np.percentile(raw_values, [1, 5, 25, 50, 75, 95, 99]))

if all_diffs:
    raw_differences = np.concatenate(all_diffs)

    print("\nRaw consecutive differences:")
    print("Mean absolute difference:",
          np.mean(np.abs(raw_differences)))
    print("Median absolute difference:",
          np.median(np.abs(raw_differences)))
    print("Maximum absolute difference:",
          np.max(np.abs(raw_differences)))
    print("Repeated fraction:",
          np.mean(raw_differences == 0))
