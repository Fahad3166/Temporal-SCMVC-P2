"""Trace WISDM activity boundaries in file order before grouping or sorting."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

from compare_wisdm_starts import VIEWS
from dataloader_wisdm_temporal import (
    _collect_files_from_dir, _default_wisdm_root, _load_sensor_file,
)


def blocks(rows):
    previous = None
    for subject, activity, timestamp, *_ in rows:
        key = subject, activity
        if key != previous:
            if previous is not None:
                yield (*previous, first, last, reversals)
            first = timestamp
            reversals = 0
        elif timestamp < last:
            reversals += 1
        previous = key
        last = timestamp
    if previous is not None:
        yield (*previous, first, last, reversals)


def inspect(root, targets):
    starts = defaultdict(dict)
    for view in sorted(VIEWS):
        files = _collect_files_from_dir(root.joinpath(*view.split("_")))[:20]
        if len(files) != 20:
            raise ValueError(f"Expected 20 files for {view}")
        for path in files:
            prior = None
            for subject, activity, first, last, reversals in blocks(_load_sensor_file(path)):
                if subject in targets:
                    by_view = starts[subject].setdefault(view, {})
                    gap = None
                    if prior and prior[0] == subject:
                        gap = first - prior[1]
                    by_view.setdefault(activity, []).append((first, gap, reversals))
                prior = subject, last
    return starts


def report(starts, targets):
    for subject, (a, b, expected_ms) in sorted(targets.items()):
        views = starts[subject]
        if set(views) != VIEWS:
            raise ValueError(f"Missing views for {subject}")
        deltas = []
        for device in ("phone", "watch"):
            sensors = [views[device + "_" + s] for s in ("accel", "gyro")]
            if any(len(sensor[k]) != 1 or sensor[k][0][2]
                   for sensor in sensors for k in (a, b)):
                raise ValueError(f"Ambiguous activity start for {subject} {device} {a}->{b}")
            # Use the same later sensor start as the interval audit.
            start_a, start_b = (max(sensor[k][0][0] for sensor in sensors) for k in (a, b))
            deltas.append(start_b - start_a)
        if abs(abs(deltas[0] - deltas[1]) / 1e6 - expected_ms) > 0.000501:
            raise ValueError(f"Interval differs from archived result for {subject}")
        yield [subject, f"{a}->{b}", *(f"{value/1e9:.6f}" for value in deltas)]
        for view, records in sorted(views.items()):
            ordered = list(records)
            for activity, runs in records.items():
                for first, gap, reversals in runs:
                    if gap is not None and gap < 0:
                        print(f"{subject} {view}: backward timestamp before {activity} "
                              f"({gap/1e9:.3f} s)", file=sys.stderr)
            if expected_ms >= 60_000:
                print(subject, view, "file order", " ".join(ordered),
                      "repeated blocks", sum(len(r)-1 for r in records.values()),
                      file=sys.stderr)


def main():
    archive = Path(__file__).resolve().parents[1] / "docs/experiments/wisdm_intervals.csv"
    with archive.open(newline="") as stream:
        targets = {int(r["subject"]): (*r["worst_pair"].split("->"), float(r["max_diff_ms"]))
                   for r in csv.DictReader(stream)}
    results = list(report(inspect(_default_wisdm_root(), targets), targets))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["subject", "pair", "phone_elapsed_s", "watch_elapsed_s"])
    writer.writerows(results)


if __name__ == "__main__":
    main()
