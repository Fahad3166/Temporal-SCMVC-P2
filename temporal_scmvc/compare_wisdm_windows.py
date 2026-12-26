"""Compare WISDM windows before standardization without writing training data."""
import csv
import sys
from itertools import chain

import numpy as np

from compare_wisdm_starts import DEVICES, LENGTH, STEP
from dataloader_wisdm_temporal import (
    _collect_files_from_dir, _default_wisdm_root, _group_by_subject_activity,
    _load_sensor_file, _resample_group_to_grid,
)

VIEWS = ("phone_accel", "phone_gyro", "watch_accel", "watch_gyro")


def read_groups(root, view):
    files = _collect_files_from_dir(root.joinpath(*view.split("_")))[:20]
    if len(files) != 20:
        raise ValueError(f"Expected 20 files for {view}")
    return _group_by_subject_activity(chain.from_iterable(map(_load_sensor_file, files)))


def compare_group(streams):
    times = {v: np.array([r[0] for r in streams[v]], dtype=np.int64) for v in VIEWS}
    if any(len(t) < 2 or np.any(np.diff(t) <= 0) for t in times.values()):
        raise ValueError("Expected strictly increasing timestamps in common groups")
    origins = {}
    for device in DEVICES:
        views = [device + "_accel", device + "_gyro"]
        start = max(times[v][0] for v in views)
        origins.update(dict.fromkeys(views, start))

    baseline = {v: _resample_group_to_grid(streams[v], STEP / 1e9)[1] for v in VIEWS}
    original = min(len(x) for x in baseline.values()) // LENGTH
    paired = min(max(0, (t[-1] - origins[v]) // STEP + 1)
                 for v, t in times.items()) // LENGTH
    n = min(original, paired)
    if n == 0:
        raise ValueError("No matching complete windows")
    grid = np.arange(n * LENGTH, dtype=np.int64) * STEP
    changed = np.zeros(n, dtype=bool)
    gap_windows = np.zeros(n, dtype=bool)
    result = dict(original=original, paired=paired, compared=n)
    for view, t in times.items():
        relative = t - origins[view]
        if grid[0] < relative[0] or grid[-1] > relative[-1]:
            raise ValueError("Grid extends beyond observed times")
        xyz = np.asarray([r[1:] for r in streams[view]], dtype=np.float32)
        query = np.arange(len(grid), dtype=np.float64) * (STEP / 1e9)
        seconds = relative / 1e9
        new = np.column_stack([np.interp(query, seconds, axis) for axis in xyz.T])
        new = new.astype(np.float32)
        old = baseline[view][:len(grid)]
        if not (np.isfinite(old).all() and np.isfinite(new).all()):
            raise ValueError("Non-finite signal")
        different = ~np.isclose(old, new, rtol=1e-5, atol=1e-8)
        mask = different.reshape(n, LENGTH, 3).any(axis=(1, 2))
        changed |= mask
        result[view + "_changed"] = int(mask.sum())

        # Exact observations at either end of a gap need no interpolation.
        right = np.searchsorted(relative, grid)
        left = np.maximum(0, right - 1)
        gap = (relative[right] != grid) & (relative[right] - relative[left] > 100_000_000)
        gap_windows |= gap.reshape(n, LENGTH).any(axis=1)
    result.update(changed=int(changed.sum()), paired_gap_windows=int(gap_windows.sum()))
    return result


def main():
    groups = {v: read_groups(_default_wisdm_root(), v) for v in VIEWS}
    keys = sorted(set.intersection(*(set(g) for g in groups.values())))
    if not keys:
        raise ValueError("No common groups")
    rows = []
    for key in keys:
        counts = compare_group({v: groups[v][key] for v in VIEWS})
        rows.append(dict(subject=key[0], activity=key[1], **counts))
        if counts["original"] != counts["paired"]:
            print("Window count changed:", key, counts["original"], "->",
                  counts["paired"], file=sys.stderr)
    print("Common groups:", len(rows), file=sys.stderr)
    for field in counts:
        print(field, sum(row[field] for row in rows), file=sys.stderr)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
