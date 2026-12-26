"""Compare intervals between activity starts on the phone and watch."""
import argparse
import csv
import sys
from collections import defaultdict

from compare_wisdm_starts import DEVICES, VIEWS


def summarize(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = int(row["subject"]), row["activity"]
        view = row["view"]
        if view not in VIEWS or view in groups[key]:
            raise ValueError(f"Unexpected or repeated view for {key}: {view}")
        groups[key][view] = int(row["first_ns"])
    if not groups:
        raise ValueError("Empty timing file")

    subjects = defaultdict(dict)
    for (subject, activity), starts in groups.items():
        if set(starts) != VIEWS:
            raise ValueError(f"Incomplete group: {subject}, {activity}")
        subjects[subject][activity] = tuple(
            max(starts[d + "_accel"], starts[d + "_gyro"]) for d in DEVICES
        )

    for subject, starts in sorted(subjects.items()):
        phone_order = sorted(starts, key=lambda a: (starts[a][0], a))
        watch_order = sorted(starts, key=lambda a: (starts[a][1], a))
        gaps = []
        ties = any(len({s[i] for s in starts.values()}) < len(starts) for i in (0, 1))
        # Compare elapsed times for the same activity pair on each clock.
        for a, b in zip(phone_order, phone_order[1:]):
            phone = starts[b][0] - starts[a][0]
            watch = starts[b][1] - starts[a][1]
            gaps.append((abs(phone - watch), a, b))
        status = "ties" if ties else "same" if phone_order == watch_order else "different"
        if not gaps:
            yield [subject, len(starts), "insufficient", 0, "", "", ""]
            continue
        worst, a, b = max(gaps)
        yield [subject, len(starts), status, len(gaps),
               sum(delta >= 100_000_000 for delta, _, _ in gaps),
               f"{worst / 1e6:.3f}", f"{a}->{b}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing_csv")
    args = parser.parse_args()
    with open(args.timing_csv, newline="") as stream:
        results = list(summarize(csv.DictReader(stream)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["subject", "activities", "order", "intervals",
                     "diff_ge_100ms", "max_diff_ms", "worst_pair"])
    writer.writerows(results)


if __name__ == "__main__":
    main()
