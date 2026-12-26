
import numpy as np
import pandas as pd

from dataloader_pamap_temporal import load_pamap2_temporal


# --------------------------------------------------
# 1. Load the same PAMAP2 temporal data
# --------------------------------------------------

dataset, dims, view, data_size, class_num = load_pamap2_temporal(
    max_samples=1000,
    window_size=50,
    stride=25,
    seed=42,
    sample_strategy="stratified",
)

# Dataset views: HR, hand IMU, chest IMU, ankle IMU
hr = dataset.views[0]

# Convert to NumPy if necessary
if hasattr(hr, "detach"):
    hr = hr.detach().cpu().numpy()

hr = np.asarray(hr, dtype=np.float64)

print("\nHR standardized data shape:", hr.shape)


# --------------------------------------------------
# 2. Basic distribution statistics
# --------------------------------------------------

values = hr.reshape(-1)

print("\n========== HR DISTRIBUTION ==========")

stats = {
    "min": np.min(values),
    "max": np.max(values),
    "mean": np.mean(values),
    "std": np.std(values),
    "median": np.median(values),
    "p01": np.percentile(values, 1),
    "p05": np.percentile(values, 5),
    "p25": np.percentile(values, 25),
    "p75": np.percentile(values, 75),
    "p95": np.percentile(values, 95),
    "p99": np.percentile(values, 99),
}

for name, value in stats.items():
    print(f"{name:>8}: {value:.6f}")


# --------------------------------------------------
# 3. Consecutive temporal differences
# --------------------------------------------------

# HR has one channel, so shape is (windows, time)
hr_2d = hr[:, :, 0]

differences = np.diff(hr_2d, axis=1).reshape(-1)

print("\n========== TEMPORAL DIFFERENCES ==========")

print("Mean absolute difference:",
      np.mean(np.abs(differences)))

print("Median absolute difference:",
      np.median(np.abs(differences)))

print("Maximum absolute difference:",
      np.max(np.abs(differences)))

print("95th percentile absolute difference:",
      np.percentile(np.abs(differences), 95))

print("99th percentile absolute difference:",
      np.percentile(np.abs(differences), 99))


# --------------------------------------------------
# 4. Repeated and extreme values
# --------------------------------------------------

print("\n========== REPEATED / EXTREME VALUES ==========")

print("Exact zero fraction:",
      np.mean(values == 0))

print("Near-zero fraction (|x| < 0.01):",
      np.mean(np.abs(values) < 0.01))

print("Fraction |x| > 3:",
      np.mean(np.abs(values) > 3))

print("Fraction |x| > 5:",
      np.mean(np.abs(values) > 5))

# Count consecutive repeated values within windows
repeated = np.isclose(hr_2d[:, 1:], hr_2d[:, :-1])

print("Consecutive repeated-value fraction:",
      np.mean(repeated))


# --------------------------------------------------
# 5. Inspect several example windows
# --------------------------------------------------

print("\n========== EXAMPLE WINDOWS ==========")

for i in range(min(5, len(hr_2d))):
    print(f"\nWindow {i}:")
    print(np.round(hr_2d[i, :], 3))


# --------------------------------------------------
# 6. Per-window variability
# --------------------------------------------------

window_std = np.std(hr_2d, axis=1)
window_mean = np.mean(hr_2d, axis=1)

print("\n========== PER-WINDOW VARIABILITY ==========")

print("Mean window std:", np.mean(window_std))
print("Median window std:", np.median(window_std))
print("Min window std:", np.min(window_std))
print("Max window std:", np.max(window_std))

print("Windows with std < 0.01:",
      np.mean(window_std < 0.01))

print("Windows with std < 0.1:",
      np.mean(window_std < 0.1))


# --------------------------------------------------
# 7. Save summary
# --------------------------------------------------

summary = pd.DataFrame([{
    **stats,
    "mean_abs_difference": np.mean(np.abs(differences)),
    "median_abs_difference": np.median(np.abs(differences)),
    "max_abs_difference": np.max(np.abs(differences)),
    "zero_fraction": np.mean(values == 0),
    "repeated_fraction": np.mean(repeated),
    "mean_window_std": np.mean(window_std),
}])

summary.to_csv("pamap2_hr_diagnostic_summary.csv", index=False)

print("\nSaved: pamap2_hr_diagnostic_summary.csv")
