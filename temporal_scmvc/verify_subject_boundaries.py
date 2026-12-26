"""Rebuild eligible starts per source file and compare with baseline loader metadata."""
import csv
import re
import sys

import numpy as np

from verify_sampled_overlap import load_pool


def eligible_starts(labels, offset):
    if len(labels) < 50:
        return np.empty(0, dtype=np.int64)
    # MHEALTH advances on the concatenated stream, even across file boundaries.
    first = (-offset) % 25
    windows = np.lib.stride_tricks.sliding_window_view(labels, 50)[first::25]
    keep = (windows == windows[:, :1]).all(axis=1)
    return offset + first + 25 * np.flatnonzero(keep)


def check(name, folder, subjects, starts):
    suffix, column = (".log", -1) if name == "mhealth" else (".dat", 1)
    offset = 0
    seen = set()
    rows = []
    for path in sorted(folder.glob("*" + suffix)):
        match = re.search(r"(\d+)$", path.stem)
        if not match or int(match[1]) in seen:
            raise ValueError(f"Missing or duplicate subject ID in {path.name}")
        subject = int(match[1])
        seen.add(subject)
        raw = np.loadtxt(path, usecols=(column,), ndmin=1)
        labels = raw[raw != 0].astype(np.int64)
        expected = eligible_starts(labels, offset)
        actual = np.sort(starts[subjects == subject])
        if not np.array_equal(expected, actual):
            raise ValueError(f"{name} subject {subject}: expected {len(expected)} "
                             f"windows, found {len(actual)} with different starts or counts")
        rows.append([name, subject, len(raw), len(labels), len(actual)])
        if name == "mhealth":
            offset += len(labels)
    if not seen or set(subjects) - seen:
        raise ValueError(f"{name}: missing subject files")
    return rows


def main():
    from dataloader_mhealth_temporal import _default_mhealth_path
    from dataloader_pamap_temporal import _default_pamap2_path

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["dataset", "subject", "raw_rows", "nonzero_activity_rows", "windows"])
    for name, folder in (("mhealth", _default_mhealth_path()),
                         ("pamap2", _default_pamap2_path())):
        subjects, starts = load_pool(name)
        writer.writerows(check(name, folder, subjects, starts))
        print(f"{name}: all {len(starts)} starts match within-file windows", file=sys.stderr)


if __name__ == "__main__":
    main()
