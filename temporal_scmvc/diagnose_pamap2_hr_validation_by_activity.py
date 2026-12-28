
from pathlib import Path
import argparse
from collections import defaultdict

import numpy as np


RECORDING_GAP = 0.015

MIN_HR_INTERVAL = 0.08
MAX_HR_INTERVAL = 0.14

TEST_A_MAX_GAP = 0.25
TEST_B_MAX_GAP = 0.35

TARGET_SUBJECTS = list(range(101, 110))

GAP_BINS = [
    ("<=0.20s", 0.0, 0.20),
    ("0.20-0.25s", 0.20, 0.25),
    ("0.25-0.35s", 0.25, 0.35),
]

# Endpoint HR change rate, in BPM per second.
DYNAMICS_BINS = [
    ("constant", 0.0, 0.0),
    ("slow_change", 0.0, 5.0),
    ("moderate_change", 5.0, 15.0),
    ("fast_change", 15.0, float("inf")),
]


def split_continuous_activity_segments(timestamps, activities):
    """
    Split at recording gaps and activity transitions.

    Each returned segment has:
    - continuous timestamps
    - one consistent activity label
    """

    if len(timestamps) == 0:
        return []

    time_gaps = np.diff(timestamps) > RECORDING_GAP
    activity_changes = activities[1:] != activities[:-1]

    split_positions = np.where(
        time_gaps | activity_changes
    )[0] + 1

    boundaries = np.concatenate((
        [0],
        split_positions,
        [len(timestamps)]
    ))

    segments = []

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if end <= start:
            continue

        segments.append((
            timestamps[start:end],
            activities[start:end],
            None
        ))

    return segments


def extract_hr_observations(timestamps, activities, hr):
    """
    Extract genuine HR observations from continuous,
    single-activity segments.
    """

    segments = []

    for times, labels, _ in split_continuous_activity_segments(
        timestamps, activities
    ):
        valid = np.isfinite(hr_segment := hr_segment_for_times(
            times, timestamps, hr
        ))

        valid_times = times[valid]
        valid_values = hr_segment[valid]

        if len(valid_values) < 2:
            continue

        # Every row in a segment has the same activity.
        activity = int(labels[0])

        segments.append((
            valid_times,
            valid_values,
            activity
        ))

    return segments


def hr_segment_for_times(segment_times, all_times, all_hr):
    """
    Retrieve HR values corresponding to the segment timestamps.

    Timestamps are retained from the original active-row sequence.
    """

    # The caller supplies a segment that is a contiguous slice
    # of the active-row sequence. Locate its original positions.
    start = np.searchsorted(all_times, segment_times[0])
    end = start + len(segment_times)

    return all_hr[start:end]


def is_normal_interval(interval):
    return MIN_HR_INTERVAL <= interval <= MAX_HR_INTERVAL


def get_gap_bin(gap):
    for name, lower, upper in GAP_BINS:
        if lower < gap <= upper:
            return name
    return None


def get_dynamics_bin(rate):
    if np.isclose(rate, 0.0):
        return "constant"

    for name, lower, upper in DYNAMICS_BINS[1:]:
        if lower < rate <= upper:
            return name

    return None


def evaluate_segments(segments, hidden_count):
    """
    Evaluate one or two hidden genuine HR readings.

    Each test sequence is drawn from a single activity segment.
    """

    records = []

    for times, values, activity in segments:
        sequence_length = hidden_count + 2

        for i in range(len(values) - sequence_length + 1):
            local_times = times[i:i + sequence_length]
            local_values = values[i:i + sequence_length]

            intervals = np.diff(local_times)

            if not all(is_normal_interval(dt) for dt in intervals):
                continue

            endpoint_gap = local_times[-1] - local_times[0]

            maximum_gap = (
                TEST_A_MAX_GAP if hidden_count == 1
                else TEST_B_MAX_GAP
            )

            if endpoint_gap > maximum_gap:
                continue

            predictions = np.interp(
                local_times[1:-1],
                [local_times[0], local_times[-1]],
                [local_values[0], local_values[-1]]
            )

            targets = local_values[1:-1]

            endpoint_rate = (
                abs(local_values[-1] - local_values[0])
                / endpoint_gap
            )

            gap_bin = get_gap_bin(endpoint_gap)
            dynamics_bin = get_dynamics_bin(endpoint_rate)

            for target, prediction in zip(targets, predictions):
                records.append({
                    "activity": activity,
                    "true": float(target),
                    "predicted": float(prediction),
                    "gap": float(endpoint_gap),
                    "gap_bin": gap_bin,
                    "endpoint_rate": float(endpoint_rate),
                    "dynamics_bin": dynamics_bin,
                })

    return records


def calculate_metrics(records):
    if not records:
        return None

    true = np.asarray([r["true"] for r in records])
    predicted = np.asarray([r["predicted"] for r in records])

    errors = predicted - true
    absolute_errors = np.abs(errors)

    return {
        "n": len(records),
        "mae": float(np.mean(absolute_errors)),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "median": float(np.median(absolute_errors)),
        "p95": float(np.percentile(absolute_errors, 95)),
        "within_1": float(np.mean(absolute_errors <= 1.0) * 100),
        "within_2": float(np.mean(absolute_errors <= 2.0) * 100),
    }


def print_metrics(title, records):
    metrics = calculate_metrics(records)

    print(f"\n{title}")
    print("-" * 78)

    if metrics is None:
        print("No eligible observations.")
        return

    print(f"Observations:              {metrics['n']:,}")
    print(f"MAE:                       {metrics['mae']:.4f} BPM")
    print(f"RMSE:                      {metrics['rmse']:.4f} BPM")
    print(f"Median absolute error:     {metrics['median']:.4f} BPM")
    print(f"95th percentile error:     {metrics['p95']:.4f} BPM")
    print(f"Within 1 BPM:              {metrics['within_1']:.2f}%")
    print(f"Within 2 BPM:              {metrics['within_2']:.2f}%")


def print_grouped_results(records, field, group_names, title):
    print(f"\n{title}")
    print("=" * 90)

    for group_name in group_names:
        group = [
            r for r in records
            if r[field] == group_name
        ]

        print_metrics(group_name, group)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Validate PAMAP2 HR interpolation by activity, "
            "endpoint gap, and HR dynamics."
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

    all_results = {
        "one_missing": [],
        "two_missing": [],
    }

    print("=" * 90)
    print("PAMAP2 HR INTERPOLATION VALIDATION BY ACTIVITY AND DYNAMICS")
    print("=" * 90)

    for subject_id in TARGET_SUBJECTS:
        file_path = data_dir / f"subject{subject_id}.dat"

        if not file_path.exists():
            print(f"WARNING: Missing {file_path}")
            continue

        data = np.loadtxt(file_path)

        timestamps = data[:, 0].astype(float)
        activities = data[:, 1].astype(int)
        hr = data[:, 2].astype(float)

        # Match the current loader's activity filtering.
        active = activities != 0

        timestamps = timestamps[active]
        activities = activities[active]
        hr = hr[active]

        # Split at recording gaps and activity changes.
        segments = extract_hr_observations(
            timestamps, activities, hr
        )

        one = evaluate_segments(segments, hidden_count=1)
        two = evaluate_segments(segments, hidden_count=2)

        all_results["one_missing"].extend(one)
        all_results["two_missing"].extend(two)

        print(
            f"Subject {subject_id}: "
            f"single-missing observations={len(one):,}, "
            f"two-missing observations={len(two):,}"
        )

    for test_name, title in [
        ("one_missing", "TEST A: ONE HIDDEN HR OBSERVATION"),
        ("two_missing", "TEST B: TWO HIDDEN HR OBSERVATIONS"),
    ]:
        records = all_results[test_name]

        print("\n" + "#" * 90)
        print(title)
        print("#" * 90)

        print_metrics("Overall", records)

        activities = sorted(set(r["activity"] for r in records))

        print_grouped_results(
            records,
            "activity",
            activities,
            "RESULTS BY ACTIVITY ID"
        )

        print_grouped_results(
            records,
            "gap_bin",
            [name for name, _, _ in GAP_BINS],
            "RESULTS BY ENDPOINT GAP"
        )

        print_grouped_results(
            records,
            "dynamics_bin",
            [name for name, _, _ in DYNAMICS_BINS],
            "RESULTS BY ENDPOINT HR CHANGE RATE"
        )

    print("\n" + "=" * 90)
    print("VALIDATION COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()
