
import os
import numpy as np

from dataloader_pamap_temporal import _default_pamap2_path

data_path = _default_pamap2_path()
files = sorted(f for f in os.listdir(data_path) if f.endswith(".dat"))

GAP_THRESHOLD = 0.015

def longest_true_run(mask):
    padded = np.concatenate(([False], mask, [False]))
    changes = np.diff(padded.astype(int))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    if len(starts) == 0:
        return 0

    return int(np.max(ends - starts))


print("========== HR MISSINGNESS WITHIN SEGMENTS ==========")

for filename in files:
    data = np.loadtxt(os.path.join(data_path, filename))

    timestamps = data[:, 0]
    activity = data[:, 1]
    hr = data[:, 2]

    # Preserve the same activity filtering as the current loader
    active_mask = activity != 0

    timestamps = timestamps[active_mask]
    hr = hr[active_mask]

    # Split the active sequence at large timestamp gaps
    split_positions = np.where(
        np.diff(timestamps) > GAP_THRESHOLD
    )[0] + 1

    timestamp_segments = np.split(timestamps, split_positions)
    hr_segments = np.split(hr, split_positions)

    print(f"\n{filename}")
    print("Number of continuous segments:", len(hr_segments))

    total_rows = 0
    total_missing = 0

    for i, (ts, segment_hr) in enumerate(
        zip(timestamp_segments, hr_segments), start=1
    ):
        valid = np.isfinite(segment_hr)
        missing = ~valid

        total_rows += len(segment_hr)
        total_missing += np.sum(missing)

        valid_positions = np.where(valid)[0]

        if len(valid_positions) == 0:
            print(
                f"Segment {i}: NO VALID HR | "
                f"rows={len(segment_hr)}"
            )
            continue

        first_valid = valid_positions[0]
        last_valid = valid_positions[-1]

        leading_missing = first_valid
        trailing_missing = len(segment_hr) - 1 - last_valid

        interior_missing = np.sum(
            missing[first_valid:last_valid + 1]
        )

        longest_run = longest_true_run(missing)

        print(
            f"Segment {i}: "
            f"rows={len(segment_hr)}, "
            f"valid_HR={np.sum(valid)}, "
            f"missing_HR={np.sum(missing)}, "
            f"leading_missing={leading_missing}, "
            f"trailing_missing={trailing_missing}, "
            f"interior_missing={interior_missing}, "
            f"longest_missing_run={longest_run}"
        )

    print(
        "Subject total:",
        f"rows={total_rows},",
        f"missing_HR={total_missing},",
        f"missing_rate={total_missing / total_rows:.4%}"
    )
