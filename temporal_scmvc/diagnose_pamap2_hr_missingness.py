
import os
import numpy as np

from dataloader_pamap_temporal import _default_pamap2_path

data_path = _default_pamap2_path()
files = sorted(f for f in os.listdir(data_path) if f.endswith(".dat"))

total_active = 0
total_missing = 0
total_valid = 0
total_valid_pairs = 0
total_repeated_pairs = 0

print("========== PAMAP2 HR MISSINGNESS ANALYSIS ==========")

for filename in files:
    data = np.loadtxt(os.path.join(data_path, filename))

    activity = data[:, 1]
    hr = data[:, 2]

    # Keep original temporal order; do not remove rows.
    active = activity != 0

    active_hr = hr[active]

    missing = ~np.isfinite(active_hr)
    valid = ~missing

    n_active = len(active_hr)
    n_missing = int(missing.sum())
    n_valid = int(valid.sum())

    # Compare only genuinely adjacent rows in the original file.
    adjacent_active = active[:-1] & active[1:]
    adjacent_valid = (
        np.isfinite(hr[:-1])
        & np.isfinite(hr[1:])
    )

    valid_pairs = adjacent_active & adjacent_valid

    differences = hr[1:][valid_pairs] - hr[:-1][valid_pairs]

    n_pairs = len(differences)
    n_repeated = int(np.sum(differences == 0))

    missing_rate = n_missing / n_active if n_active else 0
    repeated_rate = n_repeated / n_pairs if n_pairs else np.nan

    total_active += n_active
    total_missing += n_missing
    total_valid += n_valid
    total_valid_pairs += n_pairs
    total_repeated_pairs += n_repeated

    print(f"\n{filename}")
    print("Active rows:", n_active)
    print("Missing HR:", n_missing)
    print("Valid HR:", n_valid)
    print(f"Missing rate: {missing_rate:.4%}")
    print("Valid adjacent pairs:", n_pairs)
    print("Repeated valid pairs:", n_repeated)
    print(f"Repeated valid-pair rate: {repeated_rate:.4%}")

print("\n========== OVERALL RESULTS ==========")

print("Active rows:", total_active)
print("Missing HR:", total_missing)
print("Valid HR:", total_valid)

print(
    "Active-row missing rate:",
    f"{total_missing / total_active:.4%}"
)

print("Valid adjacent pairs:", total_valid_pairs)
print("Repeated valid pairs:", total_repeated_pairs)

if total_valid_pairs:
    print(
        "Repeated valid-pair rate:",
        f"{total_repeated_pairs / total_valid_pairs:.4%}"
    )
