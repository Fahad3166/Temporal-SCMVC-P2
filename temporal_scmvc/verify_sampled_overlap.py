"""Report shared rows in MHEALTH and PAMAP2 windows for the baseline runs."""
import csv
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sampling import sample_indices


def load_pool(name):
    from temporal_configs import ExperimentConfig
    from temporal_data import load_temporal_data

    with TemporaryDirectory() as tmp, redirect_stdout(sys.stderr):
        config = ExperimentConfig(
            dataset=name, condition="baseline", max_samples=None,
            sample_strategy="random", seed=42, window_size=50, stride=25,
            output_dir=tmp,
        )
        size = load_temporal_data(config)[3]
        archive, = (Path(tmp) / "indices").glob("*.npz")
        with np.load(archive, allow_pickle=False) as data:
            if int(data["window_length"]) != 50 or int(data["stride"]) != 25:
                raise ValueError("Expected length 50 and stride 25")
            if not np.array_equal(data["sampled_indices"], np.arange(size)):
                raise ValueError("Expected the complete pool in source order")
            subjects = data["subject_ids"]
            starts = data["window_starts"]
        if subjects.shape != (size,) or starts.shape != (size,) or size < 5000:
            raise ValueError(f"Unexpected window pool for {name}")
        return subjects, starts


def count_overlap(subjects, starts):
    order = np.lexsort((starts, subjects))
    same = np.diff(subjects[order]) == 0
    gaps = np.diff(starts[order])
    if np.any(same & ((gaps <= 0) | (gaps % 25 != 0))):
        raise ValueError("Repeated starts or inconsistent window spacing")

    # With length 50 and stride 25 only adjacent starts can overlap.
    pairs = same & (gaps == 25)
    affected = np.zeros(len(starts), dtype=bool)
    affected[:-1] |= pairs
    affected[1:] |= pairs
    return int(pairs.sum()), int(affected.sum())


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["dataset", "seed", "windows", "subjects", "pairs",
                     "affected", "affected_pct"])
    for name in ("mhealth", "pamap2"):
        subjects, starts = load_pool(name)
        pool = np.arange(len(starts))
        for seed in [None, *range(42, 47)]:
            idx = pool if seed is None else sample_indices(pool, 5000, seed, "random")
            pairs, affected = count_overlap(subjects[idx], starts[idx])
            writer.writerow([name, "all" if seed is None else seed, len(idx),
                             np.unique(subjects[idx]).size, pairs, affected,
                             f"{100 * affected / len(idx):.2f}"])


if __name__ == "__main__":
    main()
