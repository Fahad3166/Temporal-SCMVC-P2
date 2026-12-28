
import os
import numpy as np

from dataloader_pamap_temporal import _default_pamap2_path


# ============================================================
# CONFIGURATION
# ============================================================

data_path = _default_pamap2_path()
files = sorted(
    f for f in os.listdir(data_path)
    if f.endswith(".dat")
)

WINDOW_SIZE = 50
STRIDE = 25

RECORDING_GAP = 0.015
LONG_HR_GAP = 0.20
MIN_HR_COVERAGE = 0.05


# ============================================================
# GLOBAL COUNTERS
# ============================================================

total_windows = 0
windows_with_no_hr = 0
windows_with_long_hr_gap = 0
windows_with_low_hr_coverage = 0

total_flagged = 0

all_valid_fractions = []
all_max_hr_gaps = []


# ============================================================
# MAIN ANALYSIS
# ============================================================

print("========== HR WINDOW QUALITY ==========")

for filename in files:

    data = np.loadtxt(os.path.join(data_path, filename))

    timestamps = data[:, 0]
    labels = data[:, 1]
    hr = data[:, 2]

    # Same activity filtering as the current PAMAP2 loader
    active_mask = labels != 0

    timestamps = timestamps[active_mask]
    labels = labels[active_mask]
    hr = hr[active_mask]

    # Subject-level counters
    subject_windows = 0
    no_hr = 0
    long_gap = 0
    low_coverage = 0
    subject_flagged = 0

    subject_valid_fractions = []
    subject_max_gaps = []

    # --------------------------------------------------------
    # SLIDING WINDOW ANALYSIS
    # --------------------------------------------------------

    for start in range(
        0,
        len(timestamps) - WINDOW_SIZE + 1,
        STRIDE
    ):

        end = start + WINDOW_SIZE

        y_win = labels[start:end]
        t_win = timestamps[start:end]
        hr_win = hr[start:end]

        # Match current loader's label-consistency condition
        if not np.all(y_win == y_win[0]):
            continue

        # Exclude windows crossing recording discontinuities
        if np.any(np.diff(t_win) > RECORDING_GAP):
            continue

        # Identify valid HR observations
        valid = np.isfinite(hr_win)

        valid_fraction = np.mean(valid)

        valid_times = t_win[valid]

        if len(valid_times) >= 2:
            max_hr_gap = np.max(np.diff(valid_times))
        else:
            max_hr_gap = np.nan

        subject_windows += 1

        # ----------------------------------------------------
        # INDIVIDUAL QUALITY CONDITIONS
        # ----------------------------------------------------

        if not np.any(valid):
            no_hr += 1

        if (
            np.isfinite(max_hr_gap)
            and max_hr_gap > LONG_HR_GAP
        ):
            long_gap += 1

        if valid_fraction < MIN_HR_COVERAGE:
            low_coverage += 1

        # ----------------------------------------------------
        # COMBINED QUALITY CONDITION
        # Each window is counted only once.
        # ----------------------------------------------------

        flagged = (
            valid_fraction < MIN_HR_COVERAGE
            or not np.isfinite(max_hr_gap)
            or max_hr_gap > LONG_HR_GAP
        )

        if flagged:
            subject_flagged += 1

        subject_valid_fractions.append(valid_fraction)
        subject_max_gaps.append(max_hr_gap)

    # --------------------------------------------------------
    # UPDATE GLOBAL COUNTERS
    # --------------------------------------------------------

    total_windows += subject_windows

    windows_with_no_hr += no_hr
    windows_with_long_hr_gap += long_gap
    windows_with_low_hr_coverage += low_coverage

    total_flagged += subject_flagged

    all_valid_fractions.extend(
        subject_valid_fractions
    )

    all_max_hr_gaps.extend(
        subject_max_gaps
    )

    # --------------------------------------------------------
    # SUBJECT RESULTS
    # --------------------------------------------------------

    print(f"\n{filename}")

    print("Valid windows:", subject_windows)
    print("Windows with no HR:", no_hr)

    print(
        "Windows with HR gap > 0.20 s:",
        long_gap
    )

    print(
        "Windows with HR coverage < 5%:",
        low_coverage
    )

    print(
        "Windows failing combined HR criteria:",
        subject_flagged
    )

    print(
        "Windows retained:",
        subject_windows - subject_flagged
    )


# ============================================================
# OVERALL RESULTS
# ============================================================

print("\n========== OVERALL RESULTS ==========")

print("Total valid windows:", total_windows)

print(
    "Windows with no HR:",
    windows_with_no_hr
)

print(
    "Windows with HR gap > 0.20 s:",
    windows_with_long_hr_gap
)

print(
    "Windows with HR coverage < 5%:",
    windows_with_low_hr_coverage
)

print("\n========== COMBINED QUALITY RESULTS ==========")

print(
    "Total windows failing combined HR criteria:",
    total_flagged
)

if total_windows > 0:

    flagged_percentage = (
        100 * total_flagged / total_windows
    )

    retained_windows = total_windows - total_flagged

    retained_percentage = (
        100 * retained_windows / total_windows
    )

    print(
        f"Flagged windows percentage: "
        f"{flagged_percentage:.4f}%"
    )

    print(
        "Windows retained:",
        retained_windows
    )

    print(
        f"Retained windows percentage: "
        f"{retained_percentage:.4f}%"
    )


# ============================================================
# HR COVERAGE STATISTICS
# ============================================================

fractions = np.asarray(
    all_valid_fractions,
    dtype=np.float64
)

max_gaps = np.asarray(
    all_max_hr_gaps,
    dtype=np.float64
)

finite_gaps = max_gaps[
    np.isfinite(max_gaps)
]

print("\n========== HR COVERAGE STATISTICS ==========")

print("\nHR valid fraction per window:")

print("Mean:", np.mean(fractions))
print("Median:", np.median(fractions))

print(
    "Percentiles:",
    np.percentile(
        fractions,
        [0, 25, 50, 75, 100]
    )
)

print("\nMaximum HR observation gap per window:")

if len(finite_gaps) > 0:

    print("Mean:", np.mean(finite_gaps))
    print("Median:", np.median(finite_gaps))

    print(
        "Percentiles:",
        np.percentile(
            finite_gaps,
            [50, 90, 95, 99, 100]
        )
    )

else:
    print("No windows contain at least two valid HR observations.")

print("\n========== ANALYSIS COMPLETE ==========")
