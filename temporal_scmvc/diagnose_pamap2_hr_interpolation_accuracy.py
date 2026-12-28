
from pathlib import Path
import argparse
import numpy as np


RECORDING_GAP = 0.015

# Expected intervals between consecutive genuine HR readings.
MIN_HR_INTERVAL = 0.08
MAX_HR_INTERVAL = 0.14

TARGET_SUBJECTS = list(range(101, 110))


def get_continuous_segments(timestamps):
    """Split active timeline at recording discontinuities."""

    starts = np.concatenate((
        [0],
        np.where(np.diff(timestamps) > RECORDING_GAP)[0] + 1
    ))

    ends = np.concatenate((
        starts[1:],
        [len(timestamps)]
    ))

    return zip(starts, ends)


def get_valid_hr_observations(timestamps, hr):
    """Extract genuine HR observations from each continuous segment."""

    segments = []

    for start, end in get_continuous_segments(timestamps):
        segment_times = timestamps[start:end]
        segment_hr = hr[start:end]

        valid = np.isfinite(segment_hr)

        valid_times = segment_times[valid]
        valid_values = segment_hr[valid]

        if len(valid_values) >= 2:
            segments.append((valid_times, valid_values))

    return segments


def is_normal_hr_interval(interval):
    return MIN_HR_INTERVAL <= interval <= MAX_HR_INTERVAL


def evaluate_one_missing(segments):
    """
    Hide one genuine observation between two genuine endpoints.

    Example:
        HR(t0), hidden HR(t1), HR(t2)

    The endpoints should be approximately 0.22 seconds apart.
    """

    true_values = []
    predicted_values = []
    interval_count = 0

    for times, values in segments:
        for i in range(len(values) - 2):

            dt1 = times[i + 1] - times[i]
            dt2 = times[i + 2] - times[i + 1]

            if not (
                is_normal_hr_interval(dt1)
                and is_normal_hr_interval(dt2)
            ):
                continue

            endpoint_gap = times[i + 2] - times[i]

            if endpoint_gap > 0.25:
                continue

            prediction = np.interp(
                times[i + 1],
                [times[i], times[i + 2]],
                [values[i], values[i + 2]]
            )

            true_values.append(values[i + 1])
            predicted_values.append(prediction)
            interval_count += 1

    return (
        np.asarray(true_values),
        np.asarray(predicted_values),
        interval_count
    )


def evaluate_two_missing(segments):
    """
    Hide two consecutive genuine observations between two endpoints.

    Example:
        HR(t0), hidden HR(t1), hidden HR(t2), HR(t3)

    The endpoints should be approximately 0.33 seconds apart.
    """

    true_values = []
    predicted_values = []
    interval_count = 0

    for times, values in segments:
        for i in range(len(values) - 3):

            intervals = np.diff(times[i:i + 4])

            if not all(
                is_normal_hr_interval(dt)
                for dt in intervals
            ):
                continue

            endpoint_gap = times[i + 3] - times[i]

            if endpoint_gap > 0.35:
                continue

            predictions = np.interp(
                times[i + 1:i + 3],
                [times[i], times[i + 3]],
                [values[i], values[i + 3]]
            )

            true_values.extend(values[i + 1:i + 3])
            predicted_values.extend(predictions)

            interval_count += 1

    return (
        np.asarray(true_values),
        np.asarray(predicted_values),
        interval_count
    )


def calculate_metrics(true_values, predicted_values):
    """Calculate interpolation reconstruction errors."""

    if len(true_values) == 0:
        return None

    errors = predicted_values - true_values
    absolute_errors = np.abs(errors)

    return {
        "n": len(true_values),
        "mae": float(np.mean(absolute_errors)),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "median_abs": float(np.median(absolute_errors)),
        "p95_abs": float(np.percentile(absolute_errors, 95)),
        "within_1": float(np.mean(absolute_errors <= 1.0) * 100),
        "within_2": float(np.mean(absolute_errors <= 2.0) * 100),
    }


def inspect_subject(file_path):
    """Load original PAMAP2 HR data and prepare valid observations."""

    data = np.loadtxt(file_path)

    timestamps = data[:, 0]
    activities = data[:, 1].astype(int)
    hr = data[:, 2].astype(float)

    # Match the current loader's activity filtering.
    active_mask = activities != 0

    timestamps = timestamps[active_mask]
    hr = hr[active_mask]

    segments = get_valid_hr_observations(timestamps, hr)

    one_missing = evaluate_one_missing(segments)
    two_missing = evaluate_two_missing(segments)

    return {
        "one_missing": calculate_metrics(
            one_missing[0], one_missing[1]
        ),
        "two_missing": calculate_metrics(
            two_missing[0], two_missing[1]
        ),
        "one_intervals": one_missing[2],
        "two_intervals": two_missing[2],
    }


def combine_results(results, test_name):
    """Combine held-out observations across subjects."""

    true_values = []
    predicted_values = []

    for result in results:
        metrics = result[test_name]

        # Recompute aggregate metrics from individual observations
        # in the main loop below instead of averaging subject MAEs.
        if metrics is not None:
            true_values.append(metrics)

    return true_values


def print_metrics(title, metrics, interval_count):
    print(f"\n{title}")
    print("-" * 65)

    if metrics is None:
        print("No eligible observations.")
        return

    print(f"Eligible test intervals:          {interval_count:,}")
    print(f"Hidden genuine HR observations:    {metrics['n']:,}")
    print(f"Mean absolute error (MAE):         {metrics['mae']:.4f} BPM")
    print(f"Root mean squared error (RMSE):    {metrics['rmse']:.4f} BPM")
    print(f"Median absolute error:             {metrics['median_abs']:.4f} BPM")
    print(f"95th percentile absolute error:    {metrics['p95_abs']:.4f} BPM")
    print(f"Predictions within 1 BPM:          {metrics['within_1']:.2f}%")
    print(f"Predictions within 2 BPM:          {metrics['within_2']:.2f}%")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Validate PAMAP2 HR linear interpolation using "
            "artificially hidden genuine observations."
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
    print("PAMAP2 HR INTERPOLATION ACCURACY VALIDATION")
    print("=" * 75)

    print("Test A: Hide one genuine HR observation.")
    print("Test B: Hide two consecutive genuine HR observations.")
    print(f"Expected normal HR interval: {MIN_HR_INTERVAL}-{MAX_HR_INTERVAL}s")
    print(f"Recording gap boundary:      {RECORDING_GAP}s")

    aggregate = {
        "one_missing": [[], []],
        "two_missing": [[], []],
    }

    interval_totals = {
        "one_missing": 0,
        "two_missing": 0,
    }

    for subject_id in TARGET_SUBJECTS:
        file_path = data_dir / f"subject{subject_id}.dat"

        if not file_path.exists():
            print(f"\nWARNING: Missing file: {file_path}")
            continue

        data = np.loadtxt(file_path)

        timestamps = data[:, 0]
        activities = data[:, 1].astype(int)
        hr = data[:, 2].astype(float)

        active_mask = activities != 0

        timestamps = timestamps[active_mask]
        hr = hr[active_mask]

        segments = get_valid_hr_observations(timestamps, hr)

        one = evaluate_one_missing(segments)
        two = evaluate_two_missing(segments)

        one_metrics = calculate_metrics(one[0], one[1])
        two_metrics = calculate_metrics(two[0], two[1])

        print("\n" + "#" * 75)
        print(f"SUBJECT {subject_id}")
        print("#" * 75)

        print_metrics(
            "Test A: One hidden observation",
            one_metrics,
            one[2]
        )

        print_metrics(
            "Test B: Two hidden observations",
            two_metrics,
            two[2]
        )

        aggregate["one_missing"][0].extend(one[0])
        aggregate["one_missing"][1].extend(one[1])
        aggregate["two_missing"][0].extend(two[0])
        aggregate["two_missing"][1].extend(two[1])

        interval_totals["one_missing"] += one[2]
        interval_totals["two_missing"] += two[2]

    print("\n" + "=" * 75)
    print("AGGREGATE RESULTS: ALL AVAILABLE SUBJECTS")
    print("=" * 75)

    for test_name, title in [
        ("one_missing", "AGGREGATE TEST A: ONE HIDDEN OBSERVATION"),
        ("two_missing", "AGGREGATE TEST B: TWO HIDDEN OBSERVATIONS"),
    ]:
        true_values = np.asarray(aggregate[test_name][0])
        predicted_values = np.asarray(aggregate[test_name][1])

        metrics = calculate_metrics(true_values, predicted_values)

        print_metrics(
            title,
            metrics,
            interval_totals[test_name]
        )


if __name__ == "__main__":
    main()
