
from pathlib import Path
import sys

import numpy as np

from dataloader_pamap_temporal import interpolate_pamap2_hr


MAX_GAP = 0.25
RECORDING_GAP = 0.015


def test_subject(file_path):
    data = np.loadtxt(file_path)

    # Match the existing PAMAP2 loader's active-row filtering.
    data = data[data[:, 1] != 0]

    timestamps = data[:, 0]
    activities = data[:, 1].astype(int)
    original_hr = data[:, 2].copy()

    # Run the new helper.
    filled_hr, interpolated_mask, genuine_mask = (
        interpolate_pamap2_hr(
            timestamps=timestamps,
            activities=activities,
            hr=original_hr,
            max_gap=MAX_GAP,
            recording_gap=RECORDING_GAP,
        )
    )

    # ---------------------------------------------------------
    # 1. Basic counts
    # ---------------------------------------------------------
    genuine_count = int(genuine_mask.sum())
    interpolated_count = int(interpolated_mask.sum())
    remaining_missing = int(np.isnan(filled_hr).sum())

    # ---------------------------------------------------------
    # 2. Verify genuine observations were not modified
    # ---------------------------------------------------------
    genuine_unchanged = np.array_equal(
        filled_hr[genuine_mask],
        original_hr[genuine_mask],
    )

    # ---------------------------------------------------------
    # 3. Verify interpolation only filled originally missing HR
    # ---------------------------------------------------------
    only_missing_was_filled = bool(
        np.all(~np.isfinite(original_hr[interpolated_mask]))
    )

    # ---------------------------------------------------------
    # 4. Independently verify interpolation boundaries
    # ---------------------------------------------------------
    boundary_mask = (
        (np.diff(timestamps) > RECORDING_GAP)
        | (activities[1:] != activities[:-1])
    )

    segment_ids = np.zeros(len(timestamps), dtype=int)
    segment_ids[1:] = np.cumsum(boundary_mask)

    boundary_checks_passed = True
    invalid_interpolations = 0

    for segment_id in np.unique(segment_ids):
        segment_positions = np.where(segment_ids == segment_id)[0]

        segment_genuine = segment_positions[
            genuine_mask[segment_positions]
        ]

        segment_interpolated = segment_positions[
            interpolated_mask[segment_positions]
        ]

        for position in segment_interpolated:
            left = segment_genuine[
                segment_genuine < position
            ]
            right = segment_genuine[
                segment_genuine > position
            ]

            if len(left) == 0 or len(right) == 0:
                boundary_checks_passed = False
                invalid_interpolations += 1
                continue

            left_position = left[-1]
            right_position = right[0]

            endpoint_gap = (
                timestamps[right_position]
                - timestamps[left_position]
            )

            if (
                endpoint_gap <= 0
                or endpoint_gap > MAX_GAP
            ):
                boundary_checks_passed = False
                invalid_interpolations += 1

    # ---------------------------------------------------------
    # 5. Verify masks are mutually consistent
    # ---------------------------------------------------------
    masks_valid = (
        not np.any(genuine_mask & interpolated_mask)
        and np.array_equal(
            genuine_mask,
            np.isfinite(original_hr),
        )
        and np.array_equal(
            interpolated_mask,
            np.isfinite(filled_hr) & ~genuine_mask,
        )
    )

    print(f"\n{Path(file_path).name}")
    print("-" * 55)
    print(f"Active rows:                  {len(original_hr):,}")
    print(f"Genuine HR observations:      {genuine_count:,}")
    print(f"Interpolated HR values:       {interpolated_count:,}")
    print(f"Remaining missing HR values:  {remaining_missing:,}")

    print(f"Genuine observations intact:  {genuine_unchanged}")
    print(f"Only missing values filled:   {only_missing_was_filled}")
    print(f"Boundary checks passed:       {boundary_checks_passed}")
    print(f"Invalid interpolations:       {invalid_interpolations}")
    print(f"Masks consistent:             {masks_valid}")

    return {
        "rows": len(original_hr),
        "genuine": genuine_count,
        "interpolated": interpolated_count,
        "remaining_missing": remaining_missing,
        "genuine_unchanged": genuine_unchanged,
        "only_missing_was_filled": only_missing_was_filled,
        "boundary_checks_passed": boundary_checks_passed,
        "masks_valid": masks_valid,
    }


def main():
    if len(sys.argv) < 2:
        print(
            "Usage:\n"
            'python diagnose_pamap2_hr_interpolation_helper.py '
            '"PATH_TO_PAMAP2_Protocol"'
        )
        return

    protocol_path = Path(sys.argv[1])

    if not protocol_path.exists():
        raise FileNotFoundError(
            f"Protocol directory not found: {protocol_path}"
        )

    files = sorted(protocol_path.glob("subject*.dat"))

    if not files:
        raise FileNotFoundError(
            f"No subject*.dat files found in {protocol_path}"
        )

    results = [test_subject(file_path) for file_path in files]

    print("\n" + "=" * 65)
    print("OVERALL PAMAP2 HR INTERPOLATION TEST")
    print("=" * 65)

    total_rows = sum(r["rows"] for r in results)
    total_genuine = sum(r["genuine"] for r in results)
    total_interpolated = sum(r["interpolated"] for r in results)
    total_missing = sum(r["remaining_missing"] for r in results)

    print(f"Subjects:                     {len(results)}")
    print(f"Active rows:                  {total_rows:,}")
    print(f"Genuine HR observations:      {total_genuine:,}")
    print(f"Interpolated HR values:       {total_interpolated:,}")
    print(f"Remaining missing HR values:  {total_missing:,}")

    all_checks_passed = all(
        r["genuine_unchanged"]
        and r["only_missing_was_filled"]
        and r["boundary_checks_passed"]
        and r["masks_valid"]
        for r in results
    )

    print("\nAll validation checks passed:", all_checks_passed)


if __name__ == "__main__":
    main()
