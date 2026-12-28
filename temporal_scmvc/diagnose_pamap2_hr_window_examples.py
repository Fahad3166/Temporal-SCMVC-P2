
from pathlib import Path
import argparse
import numpy as np


WINDOW_SIZE = 50
STRIDE = 25

MIN_HR_COVERAGE = 0.05
LONG_HR_GAP = 0.20

TARGET_SUBJECTS = [101, 105, 108]


def inspect_subject(file_path):
    """
    Reproduce the current PAMAP2 preprocessing relevant to window creation.

    Activity 0 is removed before windowing, exactly as in the current loader.
    Only windows with one consistent activity label are retained.
    """

    data = np.loadtxt(file_path)

    timestamps = data[:, 0]
    activities = data[:, 1].astype(int)
    hr = data[:, 2].astype(float)

    # Match the current loader: remove activity 0 first.
    active_mask = activities != 0

    timestamps = timestamps[active_mask]
    activities = activities[active_mask]
    hr = hr[active_mask]

    windows = []

    for start in range(0, len(timestamps) - WINDOW_SIZE + 1, STRIDE):
        end = start + WINDOW_SIZE

        window_times = timestamps[start:end]
        window_labels = activities[start:end]
        window_hr = hr[start:end]

        # Match the current homogeneous-label window rule.
        if not np.all(window_labels == window_labels[0]):
            continue

        valid_mask = np.isfinite(window_hr)
        valid_indices = np.where(valid_mask)[0]

        valid_count = len(valid_indices)
        coverage = valid_count / WINDOW_SIZE

        if valid_count >= 2:
            valid_times = window_times[valid_mask]
            hr_gaps = np.diff(valid_times)
            max_gap = float(np.max(hr_gaps))
        else:
            valid_times = window_times[valid_mask]
            hr_gaps = np.array([])
            max_gap = np.inf

        flagged = (
            coverage < MIN_HR_COVERAGE
            or not np.isfinite(max_gap)
            or max_gap > LONG_HR_GAP
        )

        windows.append({
            "start": start,
            "label": int(window_labels[0]),
            "times": window_times,
            "hr": window_hr,
            "valid_indices": valid_indices,
            "valid_times": valid_times,
            "valid_count": valid_count,
            "coverage": coverage,
            "gaps": hr_gaps,
            "max_gap": max_gap,
            "flagged": flagged,
        })

    return windows


def print_window_details(subject_id, window, window_type):
    """Print the genuine HR observations and their time intervals."""

    print("\n" + "=" * 75)
    print(
        f"SUBJECT {subject_id} | {window_type} WINDOW | "
        f"Filtered start row: {window['start']}"
    )
    print("=" * 75)

    print(f"Activity label:       {window['label']}")
    print(f"Valid HR readings:    {window['valid_count']}/{WINDOW_SIZE}")
    print(f"HR coverage:          {window['coverage']:.3f}")

    if np.isfinite(window["max_gap"]):
        print(f"Maximum HR gap:       {window['max_gap']:.3f} seconds")
    else:
        print("Maximum HR gap:       Not defined (fewer than 2 readings)")

    print("\nGenuine HR observations:")
    print("-" * 55)

    if window["valid_count"] == 0:
        print("No valid HR readings in this window.")
    else:
        for index, (time_value, hr_value) in enumerate(
            zip(window["valid_times"], window["hr"][window["valid_indices"]])
        ):
            if index == 0:
                gap_text = "first observation"
            else:
                gap = window["gaps"][index - 1]
                gap_text = f"gap from previous = {gap:.3f}s"

            print(
                f"Window position {window['valid_indices'][index]:2d} | "
                f"time = {time_value:10.3f}s | "
                f"HR = {hr_value:6.1f} BPM | {gap_text}"
            )

    # Show the complete 50-row HR sequence.
    print("\nComplete 50-sample HR sequence:")
    print("(NaN means no HR observation at that timestamp.)")

    sequence = []
    for value in window["hr"]:
        if np.isfinite(value):
            sequence.append(f"{value:.1f}")
        else:
            sequence.append("NaN")

    for start in range(0, WINDOW_SIZE, 10):
        print("  " + " | ".join(sequence[start:start + 10]))

    # Report consecutive missing runs in the 100 Hz aligned sequence.
    missing = ~np.isfinite(window["hr"])
    missing_runs = []

    run_start = None

    for i, is_missing in enumerate(missing):
        if is_missing and run_start is None:
            run_start = i

        if run_start is not None and (
            not is_missing or i == WINDOW_SIZE - 1
        ):
            run_end = i - 1 if not is_missing else i

            missing_runs.append((run_start, run_end))
            run_start = None

    print("\nConsecutive missing runs:")
    if not missing_runs:
        print("  No missing runs.")
    else:
        for start, end in missing_runs:
            duration = (end - start + 1) * 0.01
            print(
                f"  Positions {start:2d}-{end:2d} | "
                f"{end - start + 1:2d} samples | "
                f"approximately {duration:.2f}s"
            )



def select_representative_windows(windows):
    """Select separate examples of long gaps, low coverage and clean windows."""

    selected = []

    # 1. Largest finite HR gap above the threshold.
    long_gap_windows = [
        w for w in windows
        if np.isfinite(w["max_gap"])
        and w["max_gap"] > LONG_HR_GAP
    ]

    if long_gap_windows:
        worst_gap = max(
            long_gap_windows,
            key=lambda w: w["max_gap"]
        )
        selected.append(("Largest finite HR gap", worst_gap))

    # 2. Lowest HR coverage.
    flagged = [w for w in windows if w["flagged"]]

    if flagged:
        lowest_coverage = min(
            flagged,
            key=lambda w: w["coverage"]
        )

        if not any(
            w["start"] == lowest_coverage["start"]
            for _, w in selected
        ):
            selected.append(("Lowest HR coverage", lowest_coverage))

    # 3. Clean comparison window.
    clean = [w for w in windows if not w["flagged"]]

    if clean:
        coverages = np.array([w["coverage"] for w in clean])
        median_coverage = np.median(coverages)

        representative_clean = min(
            clean,
            key=lambda w: abs(w["coverage"] - median_coverage)
        )

        if not any(
            w["start"] == representative_clean["start"]
            for _, w in selected
        ):
            selected.append(("Clean comparison", representative_clean))

    return selected



def main():
    parser = argparse.ArgumentParser(
        description="Inspect raw PAMAP2 HR readings inside temporal windows."
    )

    parser.add_argument(
        "data_dir",
        type=str,
        help="Directory containing subject101.dat, subject102.dat, etc."
    )

    args = parser.parse_args()
    data_dir = Path(args.data_dir)

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    print("=" * 75)
    print("PAMAP2 HEART-RATE WINDOW INSPECTION")
    print("=" * 75)
    print(f"Window size: {WINDOW_SIZE}")
    print(f"Stride: {STRIDE}")
    print(f"Long-gap threshold: {LONG_HR_GAP:.2f}s")
    print(f"Low-coverage threshold: {MIN_HR_COVERAGE:.2f}")

    for subject_id in TARGET_SUBJECTS:
        file_path = data_dir / f"subject{subject_id}.dat"

        if not file_path.exists():
            print(f"\nWARNING: Missing file: {file_path}")
            continue

        windows = inspect_subject(file_path)

        flagged_count = sum(w["flagged"] for w in windows)
        clean_count = len(windows) - flagged_count

        print("\n" + "#" * 75)
        print(f"SUBJECT {subject_id}")
        print("#" * 75)

        print(f"Total valid-label windows: {len(windows)}")
        print(f"Flagged windows:           {flagged_count}")
        print(f"Clean windows:             {clean_count}")

        selected = select_representative_windows(windows)

        if not selected:
            print("No representative windows available.")
            continue

        for window_type, window in selected:
            print_window_details(subject_id, window, window_type)


if __name__ == "__main__":
    main()
