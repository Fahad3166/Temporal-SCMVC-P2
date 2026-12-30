"""One seed of the exploratory single-LSTM placement study."""
import argparse
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
import torch

from run_har_pilot import (ROOT, CPU, batches, build, checked, kernel, optimizer,
                           shuffle_blocks, write, ExperimentConfig, load_temporal_data,
                           ContrastiveLoss, setup_seed, pretrain, contrastive_train,
                           evaluate_model)

SHAPES = {"har": (128, [3, 3, 3]), "mhealth": (50, [8, 8, 7]),
          "pamap2": (50, [1, 17, 17, 17]), "wisdm": (200, [3, 3, 3, 3])}


def mixed(position, dims, cfg):
    # Keep the 3-D input contract. Only dense branches flatten their windows.
    n = len(dims)
    if position not in range(n):
        raise ValueError(position)
    model = build(["mlp"] * n, dims, cfg)
    recurrent = build(["lstm"] * n, dims, cfg)
    model.kind = "mixed"
    for v in range(n):
        model.encoders[v] = (recurrent.encoders[v] if v == position else
                            torch.nn.Sequential(torch.nn.Flatten(1), model.encoders[v]))
    setup_seed(cfg.seed)
    return model


def choose(scores):
    # Each row has two independent sets of window positions, each with
    # (clean LSTM minus MLP agreement, clean minus shuffled LSTM agreement).
    a = np.asarray(scores, dtype=float)
    if a.ndim != 3 or a.shape[1:] != (2, 2) or not np.isfinite(a).all():
        raise ValueError("Invalid probe scores")
    eligible = np.flatnonzero((a > 0).all(axis=(1, 2)))
    if not len(eligible):
        return "mlp"
    best = max(eligible, key=lambda v: min(a[v, :, 0]))
    return "view_" + str(best)


def select(xs, dims, cfg, out):
    start = perf_counter()
    pos = np.random.default_rng([cfg.seed, 721]).permutation(1000)
    fit, halves = pos[:640], pos[640:].reshape(2, 180)
    np.savez(out / "positions.npz", fit=fit, halves=halves)
    clean, disturbed = {}, {}
    for family in ("mlp", "lstm"):
        model = build([family] * len(xs), dims, cfg)
        loader = batches([x[fit] for x in xs], cfg)
        checked(pretrain(model, loader, optimizer(model, cfg), len(xs), CPU, 1),
                len(loader))
        model.eval()
        for v, encoder in enumerate(model.encoders):
            for h, idx in enumerate(halves):
                x = xs[v][idx]
                if family == "mlp":
                    clean[h, v, family] = kernel(encoder, x.flatten(1))
                else:
                    clean[h, v, family] = kernel(encoder, x)
                    disturbed[h, v] = [kernel(encoder, torch.from_numpy(
                        shuffle_blocks(x.numpy(), [cfg.seed, h, v, r, 118])))
                        for r in range(4)]
    scores, details = [], []
    for v in range(len(xs)):
        scores.append([])
        for h in range(2):
            ref = np.mean([k for (i, u, _), k in clean.items()
                           if i == h and u != v], axis=0)
            m, l = [float(np.sum(clean[h, v, f] * ref)) for f in ("mlp", "lstm")]
            drops = [float(l - np.sum(k * ref)) for k in disturbed[h, v]]
            scores[v].append([l - m, float(np.mean(drops))])
            details.append(dict(view=v, half=h, mlp=m, lstm=l, drops=drops))
    result = dict(selected=choose(scores), scores=scores, details=details,
                  seconds=perf_counter() - start)
    write(out / "routing.json", result)
    print("Frozen selection:", result["selected"], flush=True)
    return result


def run(cfg, out):
    setup_seed(cfg.seed)
    ds, dims, n, size, classes = load_temporal_data(cfg)
    if (cfg.window_size, list(dims)) != SHAPES[cfg.dataset] or size != 1000 or n != len(dims):
        raise ValueError("Unexpected sample or view layout")
    xs = [torch.as_tensor(x, dtype=torch.float32) for x in ds.views]
    if len(xs) != n or any(x.shape != (size, cfg.window_size, d) or
                           not torch.isfinite(x).all() for x, d in zip(xs, dims)):
        raise ValueError("Invalid sensor tensors")
    route = select(xs, dims, cfg, out)
    rows = {}
    for key in ["mlp", "lstm"] + ["view_" + str(i) for i in range(n)]:
        start = perf_counter()
        print("Training", key, flush=True)
        model = (mixed(int(key[5:]), dims, cfg) if key.startswith("view_")
                 else build([key] * n, dims, cfg))
        loader = batches(xs, cfg)
        opt = optimizer(model, cfg)
        loss = ContrastiveLoss(cfg.batch_size, cfg.temperature, CPU).to(CPU)
        history = []
        for e in range(1, cfg.pre_epochs + 1):
            history.append(checked(pretrain(model, loader, opt, n, CPU, e), len(loader)))
        for group in opt.param_groups:
            group["lr"] *= 0.3
        for e in range(1, cfg.con_epochs + 1):
            history.append(checked(contrastive_train(model, loader, opt, loss, n, CPU, e),
                                   len(loader)))
        final = evaluate_model(model, CPU, ds, n, size, classes, cfg.con_epochs,
                               cfg.seed, eval_batch_size=64)
        rows[key] = dict(final=final, seconds=perf_counter() - start,
                         parameters=sum(p.numel() for p in model.parameters()))
        write(out / (key + ".json"), dict(history=history, **rows[key]))
        del opt, model
    selected = rows[route["selected"]]
    result = dict(dataset=cfg.dataset, seed=cfg.seed, selected=route["selected"],
                  selection_seconds=route["seconds"], runs=rows,
                  selected_seconds=route["seconds"] + selected["seconds"])
    write(out / "complete.json", result)
    print((out / "complete.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SHAPES, required=True)
    parser.add_argument("--seed", type=int, choices=[42, 43, 44], required=True)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = ROOT / "p2_results" / "mlp_lstm_1000_v1" / args.dataset / str(args.seed)
    cfg = ExperimentConfig(dataset=args.dataset, architecture="mlp", condition="baseline",
                           seed=args.seed, max_samples=1000, sample_strategy="random",
                           batch_size=64, pre_epochs=10, con_epochs=15,
                           output_dir=out, checkpoint_dir=out)
    print(args.dataset, args.seed, "fixed MLP, fixed LSTM and one LSTM at each of",
          len(SHAPES[args.dataset][1]), "positions. Output:", out)
    if args.plan:
        return
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "protocol.json", dict(revision=revision.strip(), dataset=args.dataset,
          seed=args.seed, threads=1, python=platform.python_version(), torch=str(torch.__version__),
          numpy=np.__version__, sklearn=sklearn.__version__, samples=1000, pre=10, joint=15,
          batch=64, probe_fit=640, probe_halves=[180, 180]))
    run(cfg, out)


if __name__ == "__main__":
    main()
