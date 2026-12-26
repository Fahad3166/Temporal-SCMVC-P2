"""Audit the generalized runner with known clusters and a worse final epoch."""
import csv
import io
import sys
from contextlib import redirect_stdout
from itertools import permutations
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import sklearn
import torch
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

import metric
import temporal_engine as engine
from temporal_configs import ExperimentConfig


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def check_accuracy():
    rng = np.random.default_rng(42)
    for k in range(1, 5):
        for m in range(1, 5):
            for _ in range(10):
                truth = np.r_[np.arange(k), rng.integers(k, size=16)]
                pred = np.r_[np.arange(m), rng.integers(m, size=len(truth) - m)]
                best = max(np.mean(np.asarray(p)[pred] == truth)
                           for p in permutations(range(max(k, m))))
                actual = metric.clustering_accuracy(11 * truth - 7, 23 * pred + 5)
                require(actual == best, "ACC differs from exhaustive matching")
    for truth, pred in [([], []), ([1], [1, 2])]:
        try:
            metric.clustering_accuracy(truth, pred)
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")


class Probe(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.marker = torch.nn.Parameter(torch.zeros(1))

    def forward(self, xs):
        # The second partition contains two examples of each class per cluster.
        h = xs[0] if self.marker.item() == 1 else xs[1]
        return [], [], [xs[1], xs[1]], h


def step(model, *args):
    with torch.no_grad():
        model.marker.fill_(args[-1])
    return {}


def run(seed, out, data):
    config = ExperimentConfig(dataset="har", seed=seed, batch_size=6,
                              pre_epochs=1, con_epochs=2, output_dir=out,
                              checkpoint_dir=out)
    predictions = []

    def fit(estimator, features):
        expected = dict(n_clusters=3, init="k-means++", n_init=10, max_iter=300,
                        tol=1e-4, algorithm="lloyd", random_state=seed)
        for key, value in expected.items():
            require(getattr(estimator, key) == value, f"Unexpected {key}")
        labels = KMeans.fit_predict(estimator, features)
        predictions.append(labels.copy())
        return labels

    class CheckedKMeans(KMeans):
        fit_predict = fit

    with patch.object(engine, "NetworkTemporal", Probe), \
         patch.object(engine, "get_device", return_value=torch.device("cpu")), \
         patch.object(engine, "load_temporal_data", return_value=(data, [3, 3], 2, 18, 3)), \
         patch.object(engine, "pretrain", return_value={}), \
         patch.object(engine, "contrastive_train", step), \
         patch.object(metric, "KMeans", CheckedKMeans):
        result = engine.run_temporal_experiment(config)

    require(len(predictions) == 2, "Expected two K-means fits")
    history = result["evaluation_history"]
    require([r["epoch"] for r in history] == [1, 2], "Unexpected epoch sequence")
    np.testing.assert_allclose([history[0][key] for key in ("acc", "nmi", "ari", "pur")], 1)
    np.testing.assert_allclose([history[1][key] for key in ("acc", "nmi", "ari", "pur")],
                               [1/3, 0, -2/15, 1/3], atol=1e-10)
    require(result["final_results"] == history[1], "Earlier result selected")
    with open(result["results_path"], newline="") as stream:
        rows = list(csv.DictReader(stream))
    require([{k: float(v) for k, v in row.items()} for row in rows] == history,
            "CSV differs from evaluation history")
    state = torch.load(result["checkpoint_path"], map_location="cpu", weights_only=True)
    require(state["marker"].item() == 2, "Earlier checkpoint selected")
    return predictions


def check_failures(data):
    case = TestCase()

    def evaluate(rows):
        return metric.valid(Probe(), "cpu", rows, 2, 18, 3, return_ari=True)

    for target in ("KMeans.fit_predict", "clustering_metrics"):
        with patch("metric." + target, side_effect=RuntimeError("audit probe")):
            with case.assertRaisesRegex(RuntimeError, "audit probe"):
                evaluate(data)
    with patch.object(metric, "clustering_metrics", return_value=(np.nan, 0, 0, 0)):
        with case.assertRaisesRegex(ValueError, "non-finite clustering score"):
            evaluate(data)
    collapsed = [([xs[0], data[0][0][1]], y, i) for xs, y, i in data]
    with case.assertRaisesRegex(ValueError, "identical"):
        evaluate(collapsed)
    corrupt = list(data)
    corrupt[0] = ([data[0][0][0], np.array([np.nan, 0, 0])], 2, 0)
    with case.assertRaisesRegex(ValueError, "non-finite evaluation features"):
        evaluate(corrupt)


def main():
    check_accuracy()
    print("ACC matched exhaustive assignment in 160 cases", file=sys.stderr)
    eye = np.eye(3, dtype=np.float32)
    data = [([eye[i // 6], eye[i % 3]], (2, 7, 19)[i // 6], i) for i in range(18)]
    rows = []
    with threadpool_limits(limits=1), redirect_stdout(sys.stderr):
        for seed in range(42, 47):
            repeats = []
            for _ in range(2):
                with TemporaryDirectory() as out, redirect_stdout(io.StringIO()):
                    repeats.append(run(seed, out, data))
            np.testing.assert_array_equal(*repeats)
            rows.append([seed, sklearn.__version__, torch.__version__, "k-means++",
                         10, "lloyd", 2, 2, 2])
        check_failures(data)
        print("Evaluation errors propagated. Invalid embeddings and scores rejected.")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["seed", "sklearn", "torch", "init", "n_init", "algorithm",
                     "repeats", "reported_epoch", "checkpoint_epoch"])
    writer.writerows(rows)


if __name__ == "__main__":
    main()
