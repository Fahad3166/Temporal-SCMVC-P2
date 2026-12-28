
import os
import numpy as np

from dataloader_pamap_temporal import _default_pamap2_path

data_path = _default_pamap2_path()
files = sorted(f for f in os.listdir(data_path) if f.endswith(".dat"))

all_hr_intervals = []

print("========== PAMAP2 SAMPLING RATE ANALYSIS ==========")

for filename in files:
    data = np.loadtxt(os.path.join(data_path, filename))

    timestamps = data[:, 0]
    hr = data[:, 2]

    # All timestamp intervals
    time_intervals = np.diff(timestamps)

    # Valid HR observations in the original recording
    valid_mask = np.isfinite(hr)
    valid_timestamps = timestamps[valid_mask]
    valid_hr = hr[valid_mask]

    # Time between consecutive valid HR observations
    hr_intervals = np.diff(valid_timestamps)

    all_hr_intervals.extend(hr_intervals.tolist())

    print(f"\n{filename}")

    print("Total rows:", len(data))
    print("Valid HR readings:", len(valid_hr))
    print("HR valid fraction:", f"{np.mean(valid_mask):.4%}")

    print(
        "Median timestamp interval:",
        np.median(time_intervals)
    )

    print(
        "Median HR reading interval:",
        np.median(hr_intervals)
    )

    print(
        "Estimated HR sampling frequency:",
        1.0 / np.median(hr_intervals),
        "Hz"
    )

    print(
        "HR interval percentiles:",
        np.round(np.percentile(hr_intervals, [10, 25, 50, 75, 90]), 4)
    )

    print("First 15 valid HR readings:")
    for t, value in zip(valid_timestamps[:15], valid_hr[:15]):
        print(f"  time={t:.3f}s, HR={value:.1f} BPM")


# Aggregate sampling interval
all_hr_intervals = np.asarray(all_hr_intervals)

print("\n========== OVERALL HR SAMPLING ==========")

print("Number of valid-to-valid intervals:", len(all_hr_intervals))

print(
    "Median HR interval:",
    np.median(all_hr_intervals),
    "seconds"
)

print(
    "Estimated HR frequency:",
    1.0 / np.median(all_hr_intervals),
    "Hz"
)

print(
    "HR interval percentiles:",
    np.round(
        np.percentile(all_hr_intervals, [10, 25, 50, 75, 90]),
        4
    )
)
