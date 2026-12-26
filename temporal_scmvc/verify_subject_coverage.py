"""Check the official HAR split and report subject coverage in random samples."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from sampling import sample_indices
from verify_sampled_overlap import load_pool
from verify_wisdm_overlap import load_pool as load_wisdm_pool

ROOT = Path(__file__).resolve().parents[1]


def check_har(train, test, reference):
    shared = np.intersect1d(train, test)
    if shared.size:
        raise ValueError(f"HAR subjects in both splits: {shared.tolist()}")
    with reference.open(newline="") as stream:
        expected = {row["split"]: row for row in csv.DictReader(stream)}
    for split, values in (("train", train), ("test", test)):
        row = expected[split]
        ids = np.unique(values)
        if (values.shape != (int(row["windows"]),)
                or len(ids) != int(row["subjects"])
                or ids.tolist() != list(map(int, row["subject_ids"].split()))):
            raise ValueError(f"HAR {split} differs from {reference}")


def pools():
    folder = ROOT / "HAR_dataset" / "UCI HAR Dataset"
    train = np.loadtxt(folder / "train/subject_train.txt", dtype=int)
    test = np.loadtxt(folder / "test/subject_test.txt", dtype=int)
    check_har(train, test, ROOT / "docs/experiments/har_subjects.csv")
    print("HAR subject IDs match the archive. No shared subjects.", file=sys.stderr)
    yield "har", train
    for name in ("mhealth", "pamap2"):
        yield name, load_pool(name)[0]
    yield "wisdm", load_wisdm_pool()[0]


def draws(name, subjects):
    if subjects.ndim != 1 or len(subjects) < 5000 or np.any(subjects < 0):
        raise ValueError(f"Invalid subject pool for {name}")
    ids, inverse = np.unique(subjects, return_inverse=True)
    pool = np.arange(len(subjects))
    for seed in range(42, 47):
        idx = sample_indices(pool, 5000, seed, "random")
        if len(idx) != 5000 or np.unique(idx).size != 5000:
            raise ValueError(f"Invalid sample for {name}, seed {seed}")
        # Keep absent subjects in the denominator when measuring imbalance.
        counts = np.bincount(inverse[idx], minlength=len(ids))
        yield seed, ids, counts


def summarize(name, subjects):
    for seed, ids, counts in draws(name, subjects):
        shares = counts / counts.sum()
        gini = np.abs(shares[:, None] - shares).sum() / (2 * len(ids))
        yield [name, seed, len(subjects), counts.sum(), len(ids), np.count_nonzero(counts),
               counts.min(), counts.max(), f"{100 * shares.max():.2f}", f"{gini:.5f}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pamap2-counts", action="store_true",
                        help="Compare each subject's eligible windows with the five samples")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.pamap2_counts:
        subjects, _ = load_pool("pamap2")
        ids, available = np.unique(subjects, return_counts=True)
        samples = {seed: counts for seed, _, counts in draws("pamap2", subjects)}
        writer.writerow(["subject", "pool_windows", "pool_share_pct", "expected_windows",
                         *[f"seed_{seed}" for seed in samples]])
        for i, subject in enumerate(ids):
            share = available[i] / len(subjects)
            writer.writerow([subject, available[i], f"{100 * share:.3f}", f"{5000 * share:.2f}",
                             *[counts[i] for counts in samples.values()]])
        return

    writer.writerow(["dataset", "seed", "pool_windows", "sample_windows",
                     "pool_subjects", "sample_subjects", "min_windows",
                     "max_windows", "max_share_pct", "gini"])
    for name, subjects in pools():
        writer.writerows(summarize(name, subjects))


if __name__ == "__main__":
    main()
