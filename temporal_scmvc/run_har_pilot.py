"""Run a paired, exploratory HAR comparison for one seed."""
import argparse
import csv
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
import torch

from loss2 import ContrastiveLoss
from network_controlled import ControlledSCMVC
from probe_temporal_order import FAMILIES, centered_kernel, propose, score, shuffle_blocks
from temporal_configs import ExperimentConfig
from temporal_data import load_temporal_data
from temporal_engine import setup_seed, pretrain, contrastive_train, evaluate_model

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def build(routes, dims, cfg):
    """Reuse the original SCMVC heads and each family's per-view initialization."""
    if len(routes) != len(dims) or not set(routes) <= set(FAMILIES + ("mlp",)):
        raise ValueError(routes)
    if "mlp" in routes and len(set(routes)) > 1:
        raise ValueError("MLP requires flattened inputs for all views")
    models = {}
    for family in dict.fromkeys(routes):
        setup_seed(cfg.seed)
        models[family] = ControlledSCMVC(family, cfg.window_size, dims,
                                        cfg.feature_dim, cfg.high_feature_dim)
    model = models[routes[0]]
    for v, family in enumerate(routes):
        model.encoders[v] = models[family].encoders[v]
    setup_seed(cfg.seed)
    return model


def batches(xs, cfg):
    # Only sensor data enter the training loop. The engine ignores both placeholders.
    data = [([x[i] for x in xs], 0, i) for i in range(len(xs[0]))]
    return torch.utils.data.DataLoader(
        data, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(cfg.seed))


def optimizer(model, cfg):
    return torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                            weight_decay=cfg.weight_decay)


def checked(stats, count):
    if (stats["successful_batches"] != count or stats["skipped_batches"]
            or not np.isfinite(stats["loss"])):
        raise RuntimeError(f"Invalid training epoch: {stats}")
    return stats


@torch.no_grad()
def kernel(encoder, x):
    return centered_kernel(torch.cat([encoder(b) for b in x.split(64)]).numpy())


def route(xs, dims, cfg, out):
    start = perf_counter()
    pos = np.random.default_rng([cfg.seed, 721]).permutation(len(xs[0]))
    fit, check = pos[:640], pos[640:]
    np.savez(out / "positions.npz", fit=fit, check=check)
    clean, disturbed = {}, {}
    for family in FAMILIES:
        model = build([family] * len(xs), dims, cfg)
        loader = batches([x[fit] for x in xs], cfg)
        checked(pretrain(model, loader, optimizer(model, cfg), len(xs), CPU, 1), len(loader))
        model.eval()
        for v, encoder in enumerate(model.encoders):
            x = xs[v][check]
            clean[v, family] = kernel(encoder, x)
            disturbed[v, family] = [
                kernel(encoder, torch.from_numpy(shuffle_blocks(
                    x.numpy(), [cfg.seed, v, r, 118]))) for r in range(4)]
    rows = score(clean, disturbed, cfg.seed)
    raw = propose(rows)
    # Exact ties use the smaller encoder. Negative gains remain visible in scores.
    routes = ["lstm" if r == "tie" else r for r in raw]
    result = dict(scores=rows, raw=raw, routes=routes, seconds=perf_counter() - start)
    write(out / "routing.json", result)
    print("Frozen routes in loader order:", routes, flush=True)
    return routes


def train(name, routes, xs, dims, cfg, ds, classes, out):
    start = perf_counter()
    print("Training", name, routes, flush=True)
    model = build(routes, dims, cfg)
    loader = batches(xs, cfg)
    opt = optimizer(model, cfg)
    loss = ContrastiveLoss(cfg.batch_size, cfg.temperature, CPU).to(CPU)
    history = []
    for epoch in range(1, cfg.pre_epochs + 1):
        history.append(checked(pretrain(model, loader, opt, len(xs), CPU, epoch), len(loader)))
    for group in opt.param_groups:
        group["lr"] *= 0.3
    for epoch in range(1, cfg.con_epochs + 1):
        history.append(checked(contrastive_train(model, loader, opt, loss, len(xs), CPU, epoch),
                               len(loader)))
    torch.save(model.state_dict(), out / (name + ".pth"))
    final = evaluate_model(model, CPU, ds, len(xs), len(ds), classes, cfg.con_epochs,
                           cfg.seed, eval_batch_size=64)
    row = dict(seed=cfg.seed, model=name, routes="/".join(routes),
               parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
               seconds=perf_counter() - start, **final)
    write(out / (name + ".json"), dict(result=row, history=history))
    return row


def run(cfg, out):
    setup_seed(cfg.seed)
    ds, dims, views, n, classes = load_temporal_data(cfg)
    if (n, views, classes, list(dims)) != (1000, 3, 6, [3, 3, 3]):
        raise ValueError("Unexpected HAR pool or missing class")
    archive, = (out / "indices").glob("*.npz")
    with np.load(archive, allow_pickle=False) as data:
        expected = np.random.default_rng(cfg.seed).choice(7352, 1000, replace=False)
        np.testing.assert_array_equal(data["sampled_indices"], expected)
    xs = [torch.as_tensor(x, dtype=torch.float32) for x in ds.views]
    if any(tuple(x.shape) != (1000, 128, 3) or not torch.isfinite(x).all() for x in xs):
        raise ValueError("Invalid HAR tensor")
    routes = route(xs, dims, cfg, out)
    models = {k: [k] * views for k in ("mlp", "tcn", "lstm")}
    models["routed"] = routes
    rows = [train(k, r, xs, dims, cfg, ds, classes, out) for k, r in models.items()]
    if len(set(routes)) == 1:
        fixed = next(row for row in rows if row["model"] == routes[0])
        if any(fixed[k] != rows[-1][k] for k in ("acc", "nmi", "ari", "pur")):
            raise RuntimeError("Uniform routing failed to reproduce the fixed model")
    with (out / "results.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out / "complete.json", rows)
    print((out / "results.csv").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42, 43, 44])
    parser.add_argument("--root", type=Path, default=ROOT / "p2_results" / "har_order_1000")
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.root.resolve() / str(args.seed)
    cfg = ExperimentConfig(dataset="har", architecture="mlp", max_samples=1000,
                           sample_strategy="random", seed=args.seed, batch_size=64,
                           pre_epochs=10, con_epochs=15, output_dir=out, checkpoint_dir=out)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    out.mkdir(parents=True, exist_ok=False)
    write(out / "protocol.json", dict(revision=revision, seed=args.seed, samples=1000,
          pre=10, joint=15, batch=64, probe_fit=640, probe_score=360, threads=1,
          python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
          sklearn=sklearn.__version__, device="cpu"))
    run(cfg, out)


if __name__ == "__main__":
    main()
