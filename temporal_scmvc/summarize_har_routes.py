"""Summarize the three paired HAR draws, keeping every assignment."""
import csv
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1] / "p2_results" / "har_routes_1000"
KEYS = ("acc", "nmi", "ari", "pur")
ROUTES = tuple("/".join(x) for x in product(("lstm", "tcn"), repeat=3))


def summarize(root, stream):
    seeds = [42, 43, 44]
    observations = []
    versions = set()
    for seed in seeds:
        folder = root / str(seed)
        versions.add(json.loads((folder / "protocol.json").read_text())["revision"])
        data = json.loads((folder / "complete.json").read_text())
        rows = {r["routes"]: r for r in data}
        if len(data) != 8 or set(rows) != set(ROUTES) or any(
                r["seed"] != seed or r["epoch"] != 15 or
                not all(isfinite(r[k]) for k in KEYS) for r in data):
            raise ValueError(f"Invalid route summary for seed {seed}")
        selected, = [r for r in data if r["model"] == "routed"]
        peers = [r for r in data if r != selected and
                 r["routes"].count("tcn") == selected["routes"].count("tcn")]
        if len(peers) != 2 or any(r["parameters"] != selected["parameters"] for r in peers):
            raise ValueError("Expected two parameter-matched alternatives")
        rows["router"] = selected
        rows["other placements"] = {k: mean(r[k] for r in peers) for k in KEYS}
        observations.append(rows)
    if len(versions) != 1:
        raise ValueError("Mixed comparison revisions")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["assignment", "reference", "metric", *seeds, "mean", "sample_sd"])
    for name in (*ROUTES, "router"):
        refs = ["score", ROUTES[0], ROUTES[-1]]
        if name == "router":
            refs.append("other placements")
        for ref in refs:
            if name == ref:
                continue
            for key in KEYS:
                values = [r[name][key] - (0 if ref == "score" else r[ref][key])
                          for r in observations]
                writer.writerow([name, ref, key, *values, mean(values), stdev(values)])


if __name__ == "__main__":
    summarize(ROOT, sys.stdout)
