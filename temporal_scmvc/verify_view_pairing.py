"""Check baseline view pairing against source rows for one random sample.

HAR uses supplied row IDs. MHEALTH counts filtered rows across files and
PAMAP2 counts them within each file. This checks loader consistency only.
"""
import csv
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.preprocessing import StandardScaler

from dataloader_har_temporal import _default_har_path
from dataloader_mhealth_temporal import _default_mhealth_path
from dataloader_pamap_temporal import _default_pamap2_path
from temporal_configs import ExperimentConfig
from temporal_data import load_temporal_data


def draw(size, config, saved):
    if size < config.max_samples:
        raise ValueError(f"Only {size} windows available")
    ids = np.random.default_rng(config.seed).choice(size, config.max_samples, replace=False)
    np.testing.assert_array_equal(saved["sampled_indices"], ids)
    return ids


def har(folder, config, saved):
    train = folder / "train"
    subjects = np.loadtxt(train / "subject_train.txt", dtype=int)
    labels = np.loadtxt(train / "y_train.txt", dtype=int) - 1
    ids = draw(len(subjects), config, saved)
    np.testing.assert_array_equal(saved["subject_ids"], subjects[ids])
    # HAR starts encode row IDs, not elapsed time.
    np.testing.assert_array_equal(saved["window_starts"], ids * 128)
    views = []
    for group in ("total_acc", "body_acc", "body_gyro"):
        axes = []
        for axis in "xyz":
            path = train / "Inertial Signals" / f"{group}_{axis}_train.txt"
            signal = np.loadtxt(path, dtype=np.float32)
            if signal.shape != (len(subjects), 128) or len(labels) != len(subjects):
                raise ValueError(f"Unexpected HAR row or channel count at {path}")
            axes.append(signal[ids])
        flat = np.stack(axes, axis=-1).reshape(-1, 3)
        z = (flat - flat.mean(0)) / (flat.std(0) + 1e-8)
        views.append(z.clip(-10, 10).reshape(-1, 128, 3))
    return labels[ids], views


def rebuild(folder, config, saved):
    global_rows = config.dataset == "mhealth"
    paths = sorted(folder.glob("*.log" if global_rows else "*.dat"))
    offset = 0
    pool = []
    rows = []
    for path in paths:
        subject = int(re.search(r"(\d+)$", path.stem)[1])
        raw = np.loadtxt(path)
        activity = raw[:, -1 if global_rows else 1].astype(int)
        keep = activity != 0
        y = activity[keep]
        first = (-offset) % 25
        for start in range(first, len(y) - 49, 25):
            if np.all(y[start:start + 50] == y[start]):
                pool.append((subject, offset + start, y[start]))
        if global_rows:
            rows.append(raw[keep, :-1].astype(np.float32))
            offset += len(y)
        del raw

    ids = draw(len(pool), config, saved)
    subjects, starts, labels = np.asarray(pool)[ids].T
    np.testing.assert_array_equal(saved["subject_ids"], subjects)
    np.testing.assert_array_equal(saved["window_starts"], starts)
    indices = starts[:, None] + np.arange(50)
    if global_rows:
        x = np.concatenate(rows)
        x = (x - x.mean(0)) / (x.std(0) + 1e-8)
        return labels - 1, np.split(x[indices], [8, 16], axis=2)

    # Read one subject at a time to keep the full PAMAP2 pool out of memory.
    x = np.empty((len(ids), 50, 52), dtype=np.float32)
    for path in paths:
        subject = int(re.search(r"(\d+)$", path.stem)[1])
        mask = subjects == subject
        raw = np.loadtxt(path)
        x[mask] = raw[raw[:, 1] != 0, 2:][indices[mask]]
        del raw
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    views = []
    for v in np.split(x, [1, 18, 35], axis=2):
        z = StandardScaler().fit_transform(v.reshape(-1, v.shape[-1]))
        views.append(z.clip(-10, 10).reshape(v.shape))
    return np.unique(labels, return_inverse=True)[1], views


def check(config, folder):
    with redirect_stdout(sys.stderr):
        dataset, dims, count, size, _ = load_temporal_data(config)
    archive, = (config.output_path / "indices").glob("*.npz")
    with np.load(archive, allow_pickle=False) as saved:
        builder = har if config.dataset == "har" else rebuild
        labels, expected = builder(folder, config, saved)
        np.testing.assert_array_equal(saved["labels"], labels)
    np.testing.assert_array_equal(dataset.labels, labels)
    np.testing.assert_array_equal(dims, [v.shape[-1] for v in expected])
    if len(dataset.views) != len(expected) or count != len(expected):
        raise ValueError("Unexpected view count")
    for i, (actual, ref) in enumerate(zip(dataset.views, expected)):
        if not np.isfinite(actual).all():
            raise ValueError(f"Nonfinite values in view {i}")
        np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=1e-6,
                                   err_msg=f"{config.dataset} view {i}")
    return [config.dataset, config.seed, size, count, expected[0].shape[1],
            sum(v.size for v in expected)]


def main():
    results = []
    for name, folder in (("har", _default_har_path()), ("mhealth", _default_mhealth_path()),
                         ("pamap2", _default_pamap2_path())):
        with TemporaryDirectory() as out:
            config = ExperimentConfig(dataset=name, seed=42, max_samples=5000,
                                      sample_strategy="random", output_dir=out)
            results.append(check(config, Path(folder)))
            print(f"{name} passed", file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["dataset", "seed", "windows", "views", "steps", "values_checked"])
    writer.writerows(results)


if __name__ == "__main__":
    main()
