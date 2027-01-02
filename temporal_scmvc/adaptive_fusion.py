"""One seed of stability-based LSTM and signal fusion. Run from repository root."""
import argparse
import csv
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
import torch

from compare_signal_fusion import (KEYS, ROOT, cluster, clustering_metrics, embed,
                                   prepare, summaries, unit)

WEIGHTS = (0., .25, .5, .75, 1.)
REPEATS = 5


def mix(h, s, alpha):
    if alpha == 0:
        return s
    if alpha == 1:
        return h
    if alpha == .5:
        return unit(np.concatenate([h, s], axis=1))
    return unit(np.concatenate([np.sqrt(alpha) * h, np.sqrt(1-alpha) * s], axis=1))


def select(h, s, classes, seed):
    """Compare two disjoint fits on common probes. No activity labels enter."""
    n = len(s)
    if len(h) != n or n < 5 * classes or classes < 2:
        raise ValueError("Invalid sample size or cluster count")
    for x in (h, s):
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("Invalid input")
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1., atol=1e-5)
    rng = np.random.default_rng(seed)
    splits = [np.split(rng.permutation(n), [2*n//5, 4*n//5]) for _ in range(REPEATS)]
    scores = {}
    for alpha in WEIGHTS:
        x = mix(h, s, alpha)
        values = []
        for j, (a, b, probe) in enumerate(splits):
            preds = []
            for side, fit in enumerate((a, b)):
                km = KMeans(n_clusters=classes, init="k-means++", n_init=3,
                            algorithm="lloyd", random_state=1000*seed + 2*j + side)
                pred = km.fit(x[fit]).predict(x[probe])
                if len(np.unique(pred)) < 2 or len(np.unique(km.labels_)) != classes:
                    raise ValueError("Degenerate stability comparison")
                preds.append(pred)
            values.append(adjusted_rand_score(*preds))
        scores[alpha] = values
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("Invalid stability")
    return max(WEIGHTS, key=lambda a: np.mean(scores[a])), scores


def evaluate(dataset, seed, pilot, root, tmp, pools):
    cfg, ds, dims, classes, records = prepare(dataset, seed, pilot, root, tmp)
    start = perf_counter()
    s = summaries(ds.views)
    h = embed("lstm", cfg, dims, ds.views, records["lstm"][0])
    chosen, scores = select(h, s, classes, seed)
    seconds = perf_counter() - start
    predictions = {a: cluster(mix(h, s, a), classes, seed) for a in WEIGHTS}
    # Restore the baseline numerical environment after fusion predictions.
    pools.restore_original_limits()
    mlp = embed("mlp", cfg, dims, ds.views, records["mlp"][0])
    baseline = cluster(mlp, classes, seed)
    y = np.array([int(ds[i][1]) for i in range(len(ds))])
    for kind, pred in (("lstm", predictions[1.]), ("mlp", baseline)):
        np.testing.assert_allclose(clustering_metrics(y, pred),
                                   [records[kind][1][k] for k in KEYS], rtol=0, atol=1e-6)
    results = {a: clustering_metrics(y, p) for a, p in predictions.items()}
    if not np.isfinite(list(results.values())).all():
        raise ValueError("Invalid metrics")
    print("Both baseline replays matched. Selected alpha:", chosen,
          "Feature extraction and selection seconds:", round(seconds, 2), file=sys.stderr)
    writer = csv.writer(sys.stdout)
    writer.writerow(["dataset", "seed", "windows", "epoch", "alpha", "selected",
                     "mean_stability", *["split_" + str(j+1) for j in range(REPEATS)], *KEYS])
    for a in WEIGHTS:
        writer.writerow([dataset, seed, len(ds), cfg.con_epochs, a, int(a == chosen),
                         np.mean(scores[a]), *scores[a], *results[a]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["har", "mhealth", "pamap2", "wisdm"])
    parser.add_argument("--seed", required=True, type=int, choices=range(42, 47))
    parser.add_argument("--source", required=True, choices=["pilot", "full"])
    args = parser.parse_args()
    pilot = args.source == "pilot"
    if pilot and (args.dataset != "har" or args.seed > 44):
        parser.error("Pilot requires HAR seed 42, 43 or 44")
    base = ROOT / "p2_results"
    root = (base / "har_order_1000" if pilot else
            base / "controlled_v1" / "full" / args.dataset) / str(args.seed)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1) as pools:
        evaluate(args.dataset, args.seed, pilot, root, Path(tmp), pools)


if __name__ == "__main__":
    main()
