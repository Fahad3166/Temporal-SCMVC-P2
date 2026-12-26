"""Audit consecutive HAR half-window matches. Write CSV to stdout."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from sampling import sample_indices


def match_left(x, subjects):
    """Return original row i when i and i+1 share a subject and match."""
    if x.shape != (len(subjects), 128, 9):
        raise ValueError("Expected 128 readings and nine channels per subject row")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite HAR values")
    match = np.isclose(x[:-1, 64:], x[1:, :64], rtol=1e-5, atol=1e-8)
    return np.flatnonzero(match.all(axis=(1, 2)) & (subjects[:-1] == subjects[1:]))


def summarize(left, subjects, indices):
    selected = np.zeros(len(subjects), dtype=bool)
    selected[indices] = True
    if not len(indices) or selected.sum() != len(indices) or np.any(indices < 0):
        raise ValueError("Expected distinct valid sample indices")
    kept = left[selected[left] & selected[left + 1]]
    affected = np.unique(np.concatenate((kept, kept + 1))).size
    return (len(indices), np.unique(subjects[indices]).size, len(kept),
            affected, f"{100 * affected / len(indices):.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--data-path", type=Path,
                        default=root / "HAR_dataset" / "UCI HAR Dataset")
    args = parser.parse_args()
    folder = args.data_path / "train"
    subjects = np.loadtxt(folder / "subject_train.txt", dtype=int)
    names = [f"{sensor}_{axis}" for sensor in ("total_acc", "body_acc", "body_gyro")
             for axis in "xyz"]
    x = np.stack([np.loadtxt(folder / "Inertial Signals" / f"{name}_train.txt")
                  for name in names], axis=-1)
    left = match_left(x, subjects)
    print(f"Source rows {len(x)}, matching pairs {len(left)}", file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["seed", "windows", "subjects", "pairs", "affected", "affected_pct"])
    # The random strategy uses only the length of the ordered pool.
    rows = np.arange(len(subjects))
    for seed in range(42, 47):
        indices = sample_indices(rows, max_samples=5000, seed=seed, strategy="random")
        writer.writerow([seed, *summarize(left, subjects, indices)])


if __name__ == "__main__":
    main()
