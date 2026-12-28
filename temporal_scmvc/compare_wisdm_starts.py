"""Estimate window counts using one time origin per device and activity."""
import argparse
import csv
from decimal import Decimal
import sys

STEP = 50_000_000
LENGTH = 200
DEVICES = ("phone", "watch")
VIEWS = {f"{d}_{s}" for d in DEVICES for s in ("accel", "gyro")}


def compare(rows):
    groups = {}
    for row in rows:
        key = int(row["subject"]), row["activity"]
        group = groups.setdefault(key, {})
        name = row["view"]
        if name not in VIEWS or name in group:
            raise ValueError(f"Unexpected or duplicate view {name} in {key}")
        group[name] = row
    if not groups:
        raise ValueError("Empty timing file")

    for (subject, activity), group in sorted(groups.items()):
        if set(group) != VIEWS:
            raise ValueError(f"Incomplete group: {subject}, {activity}")
        intervals = {}
        for name, row in group.items():
            first = int(row["first_ns"])
            span = round(Decimal(row["duration_s"]) * 1_000_000_000)
            if span < 0 or span // STEP + 1 != int(row["integer_grid_size"]):
                raise ValueError(f"Inconsistent duration for {subject}, {activity}, {name}")
            intervals[name] = first, first + span
        base = min((b - a) // STEP + 1 for a, b in intervals.values()) // LENGTH
        if any(int(r["integer_windows"]) != base for r in group.values()):
            raise ValueError("Inconsistent window counts")
        result = dict(subject=subject, activity=activity, original_windows=base)
        counts = []
        for device in DEVICES:
            # Only compare timestamps within a device.
            a, b = intervals[device + "_accel"]
            c, d = intervals[device + "_gyro"]
            overlap = min(b, d) - max(a, c)
            points = max(0, overlap // STEP + 1)
            result[device + "_gyro_minus_accel_ms"] = (c - a) / 1e6
            counts.append(points // LENGTH)
        result["paired_windows"] = min(counts)
        result["lost_windows"] = base - min(counts)
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing_csv")
    args = parser.parse_args()
    with open(args.timing_csv, newline="") as stream:
        rows = list(compare(csv.DictReader(stream)))
    active = [r for r in rows if r["original_windows"]]
    print(f"Groups with windows: {len(active)}", file=sys.stderr)
    for device in DEVICES:
        offsets = [r[device + "_gyro_minus_accel_ms"] for r in active]
        print(f"{device}: gyro later {sum(x > 0 for x in offsets)}, "
              f"earlier {sum(x < 0 for x in offsets)}, "
              f"equal {offsets.count(0)}", file=sys.stderr)
        for limit in (50, 100, 250, 500, 1000):
            affected = [r for r, x in zip(active, offsets) if abs(x) >= limit]
            print(f"  >= {limit} ms: {len(affected)} groups, "
                  f"{sum(r['original_windows'] for r in affected)} original windows",
                  file=sys.stderr)
    for key in ("original_windows", "paired_windows", "lost_windows"):
        print(f"{key}: {sum(r[key] for r in rows)}", file=sys.stderr)
    print("Groups losing windows:", sum(r["lost_windows"] > 0 for r in rows),
          file=sys.stderr)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
