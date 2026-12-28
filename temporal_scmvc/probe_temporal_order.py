"""Pilot for choosing a temporal encoder from cross-view agreement.

Example: python temporal_scmvc/probe_temporal_order.py --dataset har --seed 42
The pilot fits disposable reconstruction models. It never fits clusters.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

FAMILIES = ("tcn", "lstm")


def centered_kernel(z):
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError("Invalid probe features")
    z = z - z.mean(axis=0)
    k = z @ z.T
    scale = np.sqrt(np.sum(k * k))
    if not np.isfinite(scale) or scale < 1e-12:
        raise ValueError("Degenerate probe features")
    return k / scale


def shuffle_blocks(x, seed):
    # Keep channels together. Use the same permutations for both candidates.
    rng = np.random.default_rng(seed)
    blocks = np.array_split(np.arange(x.shape[1]), 5)
    orders = []
    for _ in range(len(x)):
        p = rng.permutation(5)
        while np.array_equal(p, np.arange(5)):
            p = rng.permutation(5)
        orders.append(np.concatenate([blocks[i] for i in p]))
    return x[np.arange(len(x))[:, None], np.stack(orders)]


def score(clean, disturbed, seed):
    # clean and disturbed map (view, family) to normalized centered kernels.
    rows = []
    for v, family in sorted(clean):
        others = [k for (u, _), k in clean.items() if u != v]
        ref = np.mean(others, axis=0)
        k = clean[v, family]
        clean_score = np.sum(k * ref)
        drops = [np.sum((k - d) * ref) for d in disturbed[v, family]]
        # Randomize correspondence across windows as a negative control.
        rng = np.random.default_rng([seed, v, 908])
        delta = k - np.mean(disturbed[v, family], axis=0)
        null = []
        for _ in range(16):
            p = rng.permutation(len(k))
            null.append(np.sum(delta * ref[np.ix_(p, p)]))
        rows.append(dict(view=v, family=family, clean=float(clean_score),
                         drops=list(map(float, drops)), gain=float(np.mean(drops)),
                         null_mean=float(np.mean(null)), null_sd=float(np.std(null, ddof=1))))
    return rows


def propose(rows):
    by_key = {(r["view"], r["family"]): r for r in rows}
    routes = []
    for v in sorted({r["view"] for r in rows}):
        t, l = [by_key[v, f]["gain"] for f in FAMILIES]
        routes.append("tcn" if t > l else "lstm" if l > t else "tie")
    return routes


def main():
    from run_baselines import POOLS, ROOT, config_for

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=list(POOLS))
    parser.add_argument("--seed", required=True, type=int, choices=range(42, 47))
    parser.add_argument("--root", type=Path, default=ROOT / "p2_results" / "order_pilot")
    args = parser.parse_args()
    import torch
    from network_controlled import ControlledSCMVC
    from temporal_data import load_temporal_data
    from temporal_engine import pretrain, setup_seed

    start = perf_counter()
    torch.set_num_threads(1)
    out = args.root.resolve() / args.dataset / str(args.seed)
    out.mkdir(parents=True, exist_ok=False)
    cfg = config_for(out, args.dataset, args.seed, "tcn", True)
    ds, dims, views, n, _ = load_temporal_data(cfg)
    if n != 5000 or views < 2:
        raise ValueError("Expected 5,000 windows and at least two views")
    order = np.random.default_rng([args.seed, 721]).permutation(n)
    fit, check = order[:1024], order[1024:1536]
    np.savez(out / "positions.npz", fit=fit, check=check)
    xs = [torch.as_tensor(x, dtype=torch.float32).cpu() for x in ds.views]
    if any(tuple(x.shape) != (n, cfg.window_size, d) for x, d in zip(xs, dims)):
        raise ValueError("Unexpected view shape")
    # Supply only sensor tensors to the reconstruction loop.
    train = [([x[int(i)] for x in xs], 0, 0) for i in fit]
    clean, disturbed = {}, {}
    for family in FAMILIES:
        setup_seed(args.seed)
        loader = torch.utils.data.DataLoader(
            train, batch_size=64, shuffle=True,
            generator=torch.Generator().manual_seed(args.seed))
        model = ControlledSCMVC(family, cfg.window_size, dims,
                                 cfg.feature_dim, cfg.high_feature_dim)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                               weight_decay=cfg.weight_decay)
        stats = pretrain(model, loader, opt, views, torch.device("cpu"), 1)
        if stats["successful_batches"] != 16 or stats["skipped_batches"]:
            raise RuntimeError("Incomplete probe training")
        model.eval()
        with torch.no_grad():
            for v, encoder in enumerate(model.encoders):
                def kernel(x):
                    features = torch.cat([encoder(b) for b in torch.from_numpy(x).split(64)])
                    return centered_kernel(features.numpy())

                x = xs[v][check].numpy()
                clean[v, family] = kernel(x)
                disturbed[v, family] = [
                    kernel(shuffle_blocks(x, [args.seed, v, r, 118])) for r in range(4)]
    rows = score(clean, disturbed, args.seed)
    result = dict(dataset=args.dataset, seed=args.seed, scores=rows,
                  proposed=propose(rows), seconds=perf_counter() - start)
    report = json.dumps(result, indent=2, allow_nan=False)
    (out / "scores.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
