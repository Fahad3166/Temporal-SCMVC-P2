"""Check for shared grid samples in four-view WISDM windows."""
import csv
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sampling import sample_indices


def load_pool():
    from temporal_configs import ExperimentConfig
    from temporal_data import load_temporal_data

    with TemporaryDirectory() as tmp, redirect_stdout(sys.stderr):
        config = ExperimentConfig(
            dataset="wisdm", window_size=200, wisdm_max_files_per_view=20,
            max_samples=None, sample_strategy="random", seed=42, output_dir=tmp,
        )
        _, dims, views, size, classes = load_temporal_data(config)
        if views != 4 or list(dims) != [3] * 4 or classes != 18 or size < 5000:
            raise ValueError(f"Unexpected WISDM pool: {dims}, {classes} classes, {size} rows")
        archive, = (Path(tmp) / "indices").glob("*.npz")
        with np.load(archive, allow_pickle=False) as data:
            if not np.array_equal(data["sampled_indices"], np.arange(size)):
                raise ValueError("Expected the complete pool in source order")
            if int(data["window_length"]) != 200 or int(data["stride"]) != 200:
                raise ValueError("Expected length and stride of 200")
            arrays = tuple(data[key] for key in ("subject_ids", "labels", "window_starts"))
            if any(a.shape != (size,) for a in arrays):
                raise ValueError("Window metadata does not match the dataset")
            return arrays


def count_overlap(subjects, activities, starts, length=200):
    # The loader restarts the sample grid for each subject and activity.
    order = np.lexsort((starts, activities, subjects))
    previous, current = order[:-1], order[1:]
    same = ((subjects[previous] == subjects[current]) &
            (activities[previous] == activities[current]))
    boundaries = np.flatnonzero(~same) + 1
    pairs = affected = 0
    for group in np.split(starts[order], boundaries):
        right = np.searchsorted(group, group + length, side="left")
        pairs += int(np.sum(right - np.arange(len(group)) - 1))
        adjacent = np.diff(group) < length
        touched = np.zeros(len(group), dtype=bool)
        touched[:-1] |= adjacent
        touched[1:] |= adjacent
        affected += int(touched.sum())
    return pairs, affected


def main():
    subjects, activities, starts = load_pool()
    pool = np.arange(len(starts))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["seed", "windows", "subjects", "pairs", "affected", "affected_pct"])
    for seed in [None, *range(42, 47)]:
        idx = pool if seed is None else sample_indices(pool, 5000, seed, "random")
        if seed is not None and (len(idx) != 5000 or np.unique(idx).size != 5000):
            raise ValueError(f"Expected 5000 distinct rows for seed {seed}")
        pairs, affected = count_overlap(subjects[idx], activities[idx], starts[idx])
        writer.writerow([seed if seed is not None else "all", len(idx),
                         np.unique(subjects[idx]).size, pairs, affected,
                         f"{100 * affected / len(idx):.2f}"])
    if np.any(starts < 0) or np.any(starts % 200):
        raise ValueError("Some starts fall outside the expected 200-sample grid")


if __name__ == "__main__":
    main()
