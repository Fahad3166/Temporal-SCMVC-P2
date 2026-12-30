"""Descriptive paired comparisons. Run after all three pilot seeds."""
import argparse
import json

import numpy as np

from pilot_mlp_lstm import ROOT, SHAPES, choose

METRICS = ("acc", "nmi", "ari", "pur")


def compare(result, route):
    runs = result["runs"]
    scores = np.array(route["scores"])
    selected = choose(scores)
    if selected != result["selected"] or selected != route["selected"]:
        raise ValueError("Selection mismatch")
    # Remove the shuffle gate, keeping the original clean advantages and budget.
    scores[:, :, 1] = 1.
    clean = choose(scores)

    def values(k):
        return np.array([runs[k]["final"][m] for m in METRICS] + [runs[k]["seconds"]])

    picked = values(selected)
    picked[-1] += route["seconds"]
    ungated = values(clean)
    # Equal charge for the common diagnostic pass in this retrospective ablation.
    ungated[-1] += route["seconds"]
    random = np.mean([values("view_" + str(i)) for i in range(len(scores))], axis=0)
    matched = values("mlp") if selected == "mlp" else random
    return clean, dict(selected=picked, mlp=values("mlp"), lstm=values("lstm"),
                       random_one=random, matched=matched, clean_only=ungated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=SHAPES)
    dataset = parser.parse_args().dataset
    rows, revisions = [], set()
    for seed in (42, 43, 44):
        folder = ROOT / "p2_results" / "mlp_lstm_1000_v1" / dataset / str(seed)

        def read(name):
            return json.loads((folder / (name + ".json")).read_text())

        p, result, route = read("protocol"), read("complete"), read("routing")
        revisions.add(p["revision"])
        if any((d["dataset"], d["seed"]) != (dataset, seed) for d in (p, result)):
            raise ValueError(folder)
        if (p["pre"], p["joint"], p["samples"], p["threads"]) != (10, 15, 1000, 1):
            raise ValueError("Schedule mismatch")
        if len(route["scores"]) != len(SHAPES[dataset][1]) or any(
                r["final"]["epoch"] != 15 for r in result["runs"].values()):
            raise ValueError("Incomplete pilot")
        clean, row = compare(result, route)
        if not np.isfinite(list(row.values())).all():
            raise ValueError("Nonfinite result")
        rows.append(row)
        print(seed, "selected", route["selected"], "clean only", clean,
              "probe seconds", round(route["seconds"], 2))
    if len(revisions) != 1:
        raise ValueError("Mixed revisions")
    print("Mean +/- sample SD in order", *METRICS, "seconds")
    for name in rows[0]:
        x = np.stack([r[name] for r in rows])
        print(name, *(f"{a:.4f} +/- {b:.4f}" for a, b in zip(x.mean(0), x.std(0, ddof=1))))
        if name != "selected":
            delta = np.stack([r["selected"] - r[name] for r in rows])
            print("  selected minus", name, "by seed", delta.round(5).tolist())
            print("  mean delta", delta.mean(0).round(5).tolist())


if __name__ == "__main__":
    main()
