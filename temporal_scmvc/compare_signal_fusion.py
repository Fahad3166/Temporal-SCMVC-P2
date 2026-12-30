"""Read-only paired evaluation of existing SCMVC checkpoints. Run from repo root."""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "temporal_scmvc"))

import numpy as np
import torch
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from metric import safe_normalize, clustering_metrics
from network_controlled import ControlledSCMVC
from temporal_configs import ExperimentConfig
from temporal_data import load_temporal_data

KEYS = ("acc", "nmi", "ari", "pur")


def unit(x):
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    return safe_normalize(x)


def summaries(xs):
    blocks = []
    for x in xs:
        x = np.asarray(x, dtype=np.float64)
        t = x.shape[1]
        parts = [x.mean(1), x.std(1)]
        for lag in (1, t // 8, t // 4):
            delta = x[:, lag:] - x[:, :-lag]
            parts.append(np.sqrt(np.mean(delta ** 2, axis=1)))
        z = np.concatenate(parts, axis=1)
        z = (z - z.mean(0)) / np.maximum(z.std(0), 1e-8)
        blocks.append(unit(z))
    return unit(np.concatenate(blocks, axis=1))


def cluster(x, classes, seed):
    if not np.isfinite(x).all() or np.std(x) < 1e-6:
        raise ValueError("Invalid features")
    return KMeans(n_clusters=classes, init="k-means++", n_init=10, max_iter=300,
                  tol=1e-4, algorithm="lloyd", random_state=seed).fit_predict(x)


@torch.no_grad()
def embed(kind, cfg, dims, views, path):
    model = ControlledSCMVC(kind, cfg.window_size, dims, cfg.feature_dim, cfg.high_feature_dim)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    model.eval()
    chunks = []
    for i in range(0, cfg.max_samples, 64):
        xs = [torch.as_tensor(v[i:i + 64], dtype=torch.float32) for v in views]
        h = model(xs)[-1]
        chunks.append(torch.nn.functional.normalize(h, dim=1, eps=1e-8).numpy())
    return unit(np.concatenate(chunks))


def check_indices(saved, current):
    with np.load(saved, allow_pickle=False) as a, np.load(current, allow_pickle=False) as b:
        for key in ("sampled_indices", "labels", "subject_ids", "window_starts"):

            np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def prepare(dataset, seed, pilot, root, tmp):
    if pilot and dataset != "har":
        raise ValueError("Only HAR has saved 1000-window order pilot checkpoints")
    n, epoch = (1000, 15) if pilot else (5000, 50)
    cfg = ExperimentConfig(dataset=dataset, architecture="mlp", condition="baseline",
                           seed=seed, max_samples=n, sample_strategy="random", batch_size=64,
                           wisdm_max_files_per_view=20,
                           pre_epochs=10 if pilot else 30, con_epochs=epoch,
                           output_dir=tmp, checkpoint_dir=tmp)
    ds, dims, count, size, classes = load_temporal_data(cfg)
    if size != n or len(ds.views) != count:
        raise ValueError("Unexpected data layout")
    current, = (tmp / "indices").glob("*.npz")
    records = {}
    for kind in ("mlp", "lstm"):
        if pilot:
            path = root / (kind + ".pth")
            final = json.loads((root / (kind + ".json")).read_text())["result"]
            if final["seed"] != seed or final["model"] != kind:
                raise ValueError("Wrong pilot record")
            saved, = (root / "indices").glob("*.npz")
        else:
            folder = root / kind
            r = json.loads((folder / "complete.json").read_text())
            ident = r["identity"]
            c = ident["config"]
            expected = dict(dataset=dataset, condition="baseline", seed=seed,
                            architecture=kind, sample_strategy="random", max_samples=n,
                            pre_epochs=30, con_epochs=50, batch_size=64, window_size=cfg.window_size)
            if ident["threads"] != 1 or any(c[k] != val for k, val in expected.items()):
                raise ValueError("Configuration mismatch")
            path, = [folder / f for f in r["files"] if f.endswith(".pth")]
            saved = folder / "indices" / r["sample"]["archive"]
            final = r["final"]
        if final["epoch"] != epoch:
            raise ValueError("Wrong checkpoint epoch")
        check_indices(saved, current)
        records[kind] = path, final
    return cfg, ds, dims, classes, records


def compare(dataset, seed, pilot, root, tmp):
    cfg, ds, dims, classes, records = prepare(dataset, seed, pilot, root, tmp)
    n, epoch = cfg.max_samples, cfg.con_epochs
    start = perf_counter()
    s = summaries(ds.views)
    predictions = {"signals": cluster(s, classes, seed)}
    for kind, (path, _) in records.items():
        h = embed(kind, cfg, dims, ds.views, path)
        predictions[kind] = cluster(h, classes, seed)
        predictions[kind + "+signals"] = cluster(unit(np.concatenate([h, s], 1)), classes, seed)
    elapsed = perf_counter() - start
    y = np.array([int(ds[i][1]) for i in range(n)])
    scores = {name: clustering_metrics(y, pred) for name, pred in predictions.items()}
    for kind, (_, final) in records.items():
        np.testing.assert_allclose(scores[kind], [final[k] for k in KEYS], rtol=0, atol=1e-6,
                                   err_msg=kind + " baseline replay failed")
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("Invalid scores")
    print("Both baseline replays matched. Feature extraction and clustering seconds:", round(elapsed, 2))
    writer = csv.writer(sys.stdout)
    writer.writerow(["dataset", "seed", "windows", "epoch", "model", *KEYS])
    for name, metrics in scores.items():
        writer.writerow([dataset, seed, n, epoch, name, *metrics])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("har", "mhealth", "pamap2"), required=True)
    parser.add_argument("--seed", type=int, required=True, choices=range(42, 47))
    parser.add_argument("--source", choices=("pilot", "full"), required=True)
    args = parser.parse_args()
    pilot = args.source == "pilot"
    if pilot and (args.dataset != "har" or args.seed > 44):
        parser.error("Pilot requires HAR seed 42, 43 or 44")
    base = ROOT / "p2_results"
    root = (base / "har_order_1000" if pilot else
            base / "controlled_v1" / "full" / args.dataset) / str(args.seed)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        compare(args.dataset, args.seed, pilot, root, Path(tmp))


if __name__ == "__main__":
    main()
