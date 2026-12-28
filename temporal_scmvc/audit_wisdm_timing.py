"""Inspect WISDM timing before each stream is shifted to its own origin."""
import csv
import sys
from collections import defaultdict

import numpy as np

VIEWS = ("phone_accel", "phone_gyro", "watch_accel", "watch_gyro")


def read_view(root, name):
    from dataloader_wisdm_temporal import _collect_files_from_dir, _load_sensor_file

    files = _collect_files_from_dir(root.joinpath(*name.split("_")))[:20]
    if len(files) != 20:
        raise ValueError(f"{name}: expected 20 files, got {len(files)}")
    groups = defaultdict(list)
    for path in files:
        for subject, activity, timestamp, *_ in _load_sensor_file(path):
            groups[subject, activity].append(timestamp)
    return groups


def audit(views, dt):
    step_ns = round(dt * 1e9)
    keys = sorted(set.intersection(*(set(views[v]) for v in VIEWS)))
    rows = []
    for subject, activity in keys:
        stats = []
        for name in VIEWS:
            raw = np.asarray(views[name][subject, activity], dtype=np.int64)
            stamps = np.unique(raw)
            gaps = np.diff(stamps) / 1e6
            span_ns = int(stamps[-1]) - int(stamps[0])
            duration = span_ns / 1e9
            stats.append(dict(
                subject=subject, activity=activity, view=name,
                first_ns=int(stamps[0]), duration_s=duration,
                duplicates=len(raw) - len(stamps),
                reversals=int(np.sum(np.diff(raw) < 0)),
                median_step_ms=float(np.median(gaps)) if gaps.size else None,
                max_gap_ms=float(gaps.max()) if gaps.size else None,
                gaps_over_100ms=int(np.sum(gaps > 100)),
                integer_grid_size=span_ns // step_ns + 1,
                grid_size=int(np.floor(duration / dt)) + 1,
            ))
        windows = min(r["grid_size"] for r in stats) // 200
        exact = min(r["integer_grid_size"] for r in stats) // 200
        span = np.ptp([r["duration_s"] for r in stats])
        for r in stats:
            r.update(windows=windows, integer_windows=exact, duration_spread_s=span)
            rows.append(r)
    return rows


def main():
    from dataloader_wisdm_temporal import _default_wisdm_root, WISDM_TARGET_DT

    views = {name: read_view(_default_wisdm_root(), name) for name in VIEWS}
    rows = audit(views, WISDM_TARGET_DT)
    active = [r for r in rows if r["windows"]]
    if not active:
        raise ValueError("No common groups with complete windows")
    groups = active[::4]
    print(f"Common groups: {len(rows)//4}, with windows: {len(groups)}, "
          f"subjects: {len(set(r['subject'] for r in groups))}, "
          f"windows: {sum(r['windows'] for r in groups)}", file=sys.stderr)
    delta = [r["integer_windows"] - r["windows"] for r in rows[::4]]
    print(f"Integer grid check: {np.count_nonzero(delta)} groups differ, "
          f"net change {sum(delta)} windows", file=sys.stderr)
    for name in VIEWS:
        part = [r for r in active if r["view"] == name]
        print(f"{name}: {len(views[name])} source groups, "
              f"median group step {np.median([r['median_step_ms'] for r in part]):.3f} ms, "
              f"duplicates {sum(r['duplicates'] for r in part)}, "
              f"reversals {sum(r['reversals'] for r in part)}, "
              f"groups with gaps >100 ms {sum(r['max_gap_ms'] > 100 for r in part)}, "
              f"largest gap {max(r['max_gap_ms'] for r in part):.2f} ms", file=sys.stderr)
    for i, device in ((0, "phone"), (2, "watch")):
        offsets = [abs(active[j]["first_ns"] - active[j+1]["first_ns"]) / 1e6
                   for j in range(i, len(active), 4)]
        print(f"{device} absolute accel/gyro first timestamp difference (ms), "
              f"median/p95/max: {np.round(np.percentile(offsets, [50, 95, 100]), 3)}",
              file=sys.stderr)
    spread = [r["duration_spread_s"] for r in groups]
    print("Within-group duration spread (s), median/p95/max:",
          np.round(np.percentile(spread, [50, 95, 100]), 3), file=sys.stderr)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
