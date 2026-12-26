
from pathlib import Path
import argparse
import numpy as np


WINDOW_SIZE = 50
STRIDE = 25

# A gap larger than this indicates a recording discontinuity.
RECORDING_GAP = 0.015

# Candidate maximum intervals between genuine HR observations.
THRESHOLDS = [0.15, 0.25, 0.35]

TARGET_SUBJECTS = list(range(101, 110))


def interpolate_hr_within_segments(timestamps, hr, threshold):
    """
    Interpolate missing HR positions only when they are bracketed by
    two genuine HR readings whose timestamp difference is <= threshold.

    Recording discontinuities are handled separately. No extrapolation
    is performed before the first or after the last genuine reading.

    Returns:
        filled_hr: HR array with eligible missing positions interpolated.
        interpolated_mask: True only at newly interpolated positions.
    """

    filled_hr = hr.copy()
    interpolated_mask = np.zeros(len(hr), dtype=bool)

    if len(timestamps) == 0:
        return filled_hr, interpolated_mask

    # Split the active timeline at large timestamp discontinuities.
    segment_starts = np.concatenate((
        [0],
        np.where(np.diff(timestamps) > RECORDING_GAP)[0] + 1
    ))
    segment_ends = np.concatenate((
        segment_starts[1:],
        [len(timestamps)]
    ))

    for start, end in zip(segment_starts, segment_ends):
        segment_hr = hr[start:end]
        segment_times = timestamps[start:end]

        valid_indices = np.flatnonzero(np.isfinite(segment_hr))

        # Need at least two genuine observations to interpolate.
        if len(valid_indices) < 2:
            continue

        # Examine consecutive genuine HR observations.
        for left_idx, right_idx in zip(
            valid_indices[:-1], valid_indices[1:]
        ):
            time_gap = (
                segment_times[right_idx] - segment_times[left_idx]
            )

            # Reject long gaps and invalid/non-positive intervals.
            if time_gap <= 0 or time_gap > threshold:
                continue

            # There are no genuine readings between consecutive valid
            # indices, so all interior positions are missing.
            if right_idx - left_idx <= 1:
                continue

            interior = np.arange(left_idx + 1, right_idx)

            estimated_values = np.interp(
                segment_times[interior],
                [
                    segment_times[left_idx],
                    segment_times[right_idx]
                ],
                [
                    segment_hr[left_idx],
                    segment_hr[right_idx]
                ]
            )

            global_indices = start + interior

            filled_hr[global_indices] = estimated_values
            interpolated_mask[global_indices] = True

    return filled_hr, interpolated_mask


def get_valid_label_window_starts(labels):
    """Return starts of windows with one consistent activity label."""

    starts = []

    for start in range(0, len(labels) - WINDOW_SIZE + 1, STRIDE):
        end = start + WINDOW_SIZE

        if np.all(labels[start:end] == labels[start]):
            starts.append(start)

    return np.asarray(starts, dtype=np.int64)


def evaluate_windows(hr, filled_hr, interpolated_mask, starts):
    """Calculate baseline and post-interpolation window statistics."""

    genuine_counts = []
    interpolated_counts = []
    remaining_missing_counts = []

    for start in starts:
        end = start + WINDOW_SIZE

        original_window = hr[start:end]
        filled_window = filled_hr[start:end]
        estimated_window = interpolated_mask[start:end]

        genuine_count = int(np.isfinite(original_window).sum())
        interpolated_count = int(estimated_window.sum())
        remaining_missing_count = int(
            (~np.isfinite(filled_window)).sum()
        )

        genuine_counts.append(genuine_count)
        interpolated_counts.append(interpolated_count)
        remaining_missing_counts.append(remaining_missing_count)

    genuine_counts = np.asarray(genuine_counts, dtype=np.int64)
    interpolated_counts = np.asarray(
        interpolated_counts, dtype=np.int64
    )
    remaining_missing_counts = np.asarray(
        remaining_missing_counts, dtype=np.int64
    )

    total_windows = len(starts)

    if total_windows == 0:
        return {
            "windows": 0,
            "no_genuine": 0,
            "low_genuine": 0,
            "no_hr_after": 0,
            "low_after": 0,
            "genuine_positions": 0,
            "interpolated_positions": 0,
            "remaining_missing_positions": 0,
        }

    filled_counts = WINDOW_SIZE - remaining_missing_counts

    return {
        "windows": total_windows,

        # Original HR availability.
        "no_genuine": int(np.sum(genuine_counts == 0)),
        "low_genuine": int(
            np.sum(genuine_counts / WINDOW_SIZE < 0.05)
        ),

        # Availability after the simulated interpolation.
        "no_hr_after": int(np.sum(filled_counts == 0)),
        "low_after": int(
            np.sum(filled_counts / WINDOW_SIZE < 0.05)
        ),

        # Counts across all window positions. Overlapping windows
        # intentionally contribute repeated positions here.
        "genuine_positions": int(np.sum(genuine_counts)),
        "interpolated_positions": int(np.sum(interpolated_counts)),
        "remaining_missing_positions": int(
            np.sum(remaining_missing_counts)
        ),
    }


def inspect_subject(file_path):
    """Load a subject and reproduce the current active-row windowing."""

    data = np.loadtxt(file_path)

    timestamps = data[:, 0]
    activities = data[:, 1].astype(int)
    hr = data[:, 2].astype(float)

    # Match the current PAMAP2 loader.
    active_mask = activities != 0

    timestamps = timestamps[active_mask]
    activities = activities[active_mask]
    hr = hr[active_mask]

    starts = get_valid_label_window_starts(activities)

    results = {}

    for threshold in THRESHOLDS:
        filled_hr, interpolated_mask = interpolate_hr_within_segments(
            timestamps,
            hr,
            threshold
        )

        window_stats = evaluate_windows(
            hr,
            filled_hr,
            interpolated_mask,
            starts
        )

        results[threshold] = {
            "windows": window_stats,

            # Unique active-timeline positions, not overlapping windows.
            "timeline_rows": len(hr),
            "genuine_rows": int(np.isfinite(hr).sum()),
            "interpolated_rows": int(interpolated_mask.sum()),
            "remaining_missing_rows": int(
                (~np.isfinite(filled_hr)).sum()
            ),
        }

    return results


def empty_totals():
    return {
        "windows": 0,
        "no_genuine": 0,
        "low_genuine": 0,
        "no_hr_after": 0,
        "low_after": 0,
        "genuine_positions": 0,
        "interpolated_positions": 0,
        "remaining_missing_positions": 0,
        "timeline_rows": 0,
        "genuine_rows": 0,
        "interpolated_rows": 0,
        "remaining_missing_rows": 0,
    }


def add_to_totals(total, result):
    for key in total:
        if key in result["windows"]:
            total[key] += result["windows"][key]
        elif key in result:
            total[key] += result[key]


def print_summary(name, total):
    windows = total["windows"]

    print(f"\n{name}")
    print("-" * 75)
    print(f"Valid-label windows:                 {windows:,}")

    if windows == 0:
        return

    print(
        f"Windows with zero genuine HR:        "
        f"{total['no_genuine']:,} "
        f"({100 * total['no_genuine'] / windows:.3f}%)"
    )
    print(
        f"Windows with genuine coverage <5%:   "
        f"{total['low_genuine']:,} "
        f"({100 * total['low_genuine'] / windows:.3f}%)"
    )
    print(
        f"Windows with zero HR after filling:  "
        f"{total['no_hr_after']:,} "
        f"({100 * total['no_hr_after'] / windows:.3f}%)"
    )
    print(
        f"Windows with coverage <5% after:     "
        f"{total['low_after']:,} "
        f"({100 * total['low_after'] / windows:.3f}%)"
    )

    total_positions = windows * WINDOW_SIZE

    print("\nWindow-position composition (overlap counted):")
    print(
        f"  Genuine HR positions:              "
        f"{total['genuine_positions']:,} "
        f"({100 * total['genuine_positions'] / total_positions:.2f}%)"
    )
    print(
        f"  Interpolated positions:             "
        f"{total['interpolated_positions']:,} "
        f"({100 * total['interpolated_positions'] / total_positions:.2f}%)"
    )
    print(
        f"  Still missing positions:            "
        f"{total['remaining_missing_positions']:,} "
        f"({100 * total['remaining_missing_positions'] / total_positions:.2f}%)"
    )

    print("\nUnique active-timeline composition (no window overlap):")
    timeline_rows = total["timeline_rows"]

    print(f"  Active timeline rows:               {timeline_rows:,}")

    if timeline_rows > 0:
        print(
            f"  Genuine HR rows:                    "
            f"{total['genuine_rows']:,} "
            f"({100 * total['genuine_rows'] / timeline_rows:.2f}%)"
        )
        print(
            f"  Interpolated rows:                  "
            f"{total['interpolated_rows']:,} "
            f"({100 * total['interpolated_rows'] / timeline_rows:.2f}%)"
        )
        print(
            f"  Still missing rows:                 "
            f"{total['remaining_missing_rows']:,} "
            f"({100 * total['remaining_missing_rows'] / timeline_rows:.2f}%)"
        )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare timestamp-aware PAMAP2 HR interpolation thresholds."
        )
    )

    parser.add_argument(
        "data_dir",
        type=str,
        help="Directory containing subject101.dat through subject109.dat."
    )

    args = parser.parse_args()
    data_dir = Path(args.data_dir)

    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}"
        )

    print("=" * 75)
    print("PAMAP2 HR INTERPOLATION THRESHOLD COMPARISON")
    print("=" * 75)
    print(f"Window size:             {WINDOW_SIZE}")
    print(f"Stride:                  {STRIDE}")
    print(f"Recording gap boundary:  {RECORDING_GAP:.3f}s")
    print(f"Interpolation thresholds: {THRESHOLDS}")
    print("\nInterpolation rules:")
    print("- Only genuine observations are used as interpolation endpoints.")
    print("- No extrapolation is performed.")
    print("- No interpolation across recording discontinuities.")
    print("- Activity-0 rows are removed, matching the current loader.")

    aggregate = {
        threshold: empty_totals()
        for threshold in THRESHOLDS
    }

    for subject_id in TARGET_SUBJECTS:
        file_path = data_dir / f"subject{subject_id}.dat"

        if not file_path.exists():
            print(f"\nWARNING: Missing file: {file_path}")
            continue

        subject_results = inspect_subject(file_path)

        print("\n" + "#" * 75)
        print(f"SUBJECT {subject_id}")
        print("#" * 75)

        for threshold in THRESHOLDS:
            result = subject_results[threshold]
            total = aggregate[threshold]

            add_to_totals(total, result)

            stats = result["windows"]
            timeline_rows = result["timeline_rows"]

            print(f"\nThreshold: {threshold:.2f}s")
            print(f"  Valid-label windows:             {stats['windows']:,}")
            print(
                f"  Genuine HR rows:                 "
                f"{result['genuine_rows']:,}"
            )
            print(
                f"  Newly interpolated timeline rows: "
                f"{result['interpolated_rows']:,}"
            )
            print(
                f"  Remaining missing timeline rows: "
                f"{result['remaining_missing_rows']:,}"
            )

            if timeline_rows > 0:
                print(
                    f"  Timeline rows interpolated:      "
                    f"{100 * result['interpolated_rows'] / timeline_rows:.2f}%"
                )

            print(
                f"  Windows with zero HR after fill: "
                f"{stats['no_hr_after']:,}"
            )
            print(
                f"  Windows with coverage <5% after: "
                f"{stats['low_after']:,}"
            )

    print("\n" + "=" * 75)
    print("AGGREGATE RESULTS: ALL AVAILABLE SUBJECTS")
    print("=" * 75)

    for threshold in THRESHOLDS:
        print_summary(
            f"MAXIMUM INTERPOLATION GAP = {threshold:.2f}s",
            aggregate[threshold]
        )


if __name__ == "__main__":
    main()
