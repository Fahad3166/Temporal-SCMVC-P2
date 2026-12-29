"""Report every planned pooling contrast within each seed."""
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1] / "p2_results" / "pamap2_pooling_1000"
KEYS = ("acc", "nmi", "ari", "pur")
SEEDS = (42, 43, 44)


def summarize(root, stream):
    models = ["mlp_flat"] + [f"{family}_{mode}" for family in ("lstm", "tcn")
                             for mode in ("global", "halves", "sorted")]
    draws = []
    common = None
    for seed in SEEDS:
        path = root / str(seed)
        info = json.loads((path / "protocol.json").read_text())
        if info.pop("seed") != seed or not info.pop("data_sha256"):
            raise ValueError(path)
        if common is not None and info != common:
            raise ValueError("Mixed protocols")
        common = info
        rows = json.loads((path / "complete.json").read_text())
        draw = {r["family"] + "_" + r["pooling"]: r for r in rows}
        if len(rows) != 7 or set(draw) != set(models) or any(
                r["seed"] != seed or r["epoch"] != 15 or
                not all(isfinite(r[k]) for k in KEYS) for r in rows):
            raise ValueError(path)
        draws.append(draw)
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["model", "subtract", "metric", *SEEDS, "mean", "sample_sd"])
    contrasts = [(name, "") for name in models]
    for family in ("lstm", "tcn"):
        ordered = family + "_halves"
        contrasts.extend([(ordered, family + "_global"), (ordered, family + "_sorted"),
                          (ordered, "mlp_flat"), (family + "_global", "mlp_flat")])
    for name, ref in contrasts:
        for key in KEYS:
            values = [d[name][key] - (d[ref][key] if ref else 0) for d in draws]
            writer.writerow([name, ref, key, *values, mean(values), stdev(values)])


if __name__ == "__main__":
    summarize(ROOT, sys.stdout)
