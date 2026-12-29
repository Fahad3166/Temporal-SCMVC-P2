"""Complete the eight HAR temporal assignments, one pilot seed at a time."""
import argparse
import csv
import json
import platform
import subprocess
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
import sklearn
import torch

import run_har_pilot as pilot

ROOT = pilot.ROOT / "p2_results"
ROUTES = tuple(product(("lstm", "tcn"), repeat=3))
METRICS = ("acc", "nmi", "ari", "pur")


def read(path):
    return json.loads(path.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(folder, name, route, cfg):
    data = read(folder / (name + ".json"))
    row = data["result"]
    check((row["seed"], row["model"], row["routes"], row["epoch"]) ==
          (cfg.seed, name, "/".join(route), cfg.con_epochs), folder)
    check(all(np.isfinite(row[k]) for k in METRICS), folder)
    check(len(data["history"]) == cfg.pre_epochs + cfg.con_epochs, folder)
    for epoch in data["history"]:
        pilot.checked(epoch, 15)
    check((folder / (name + ".pth")).stat().st_size > 0, folder)
    return row


def inputs(old, cfg, work):
    protocol = read(old / "protocol.json")
    expected = dict(seed=cfg.seed, samples=1000, batch=64, pre=10, joint=15,
                    device="cpu", threads=1, python=platform.python_version(),
                    torch=str(torch.__version__), numpy=np.__version__, sklearn=sklearn.__version__)
    for key, value in expected.items():
        check(protocol[key] == value, f"Pilot mismatch for {key}")
    check(protocol["revision"].startswith("3982fe2"), "Unexpected pilot revision")
    records = read(old / "complete.json")
    check(len(records) == 4, "Expected four pilot records")
    selected = tuple(read(old / "routing.json")["routes"])
    check(selected in ROUTES and len(set(selected)) == 2, "Expected a mixed pilot route")
    rows = {}
    for name, route in [("tcn", ("tcn",)*3), ("lstm", ("lstm",)*3), ("routed", selected)]:
        row = verify(old, name, route, cfg)
        check(row in records, f"Inconsistent pilot record for {name}")
        rows[route] = row

    pilot.setup_seed(cfg.seed)
    ds, dims, views, n, classes = pilot.load_temporal_data(cfg)
    check((list(dims), views, n, classes) == ([3]*3, 3, 1000, 6), "HAR dimensions changed")
    source, = (old / "indices").glob("*.npz")
    current, = (work / "indices").glob("*.npz")
    with np.load(source, allow_pickle=False) as a, np.load(current, allow_pickle=False) as b:
        for key in ("sampled_indices", "subject_ids", "window_starts", "labels"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a["sampled_indices"],
                                      np.random.default_rng(cfg.seed).choice(7352, 1000, replace=False))
    xs = [torch.as_tensor(x, dtype=torch.float32) for x in ds.views]
    check(all(tuple(x.shape) == (1000, 128, 3) and torch.isfinite(x).all()
              for x in xs), "Invalid HAR view")
    return rows, xs, dims, ds, classes, protocol


def compare(mode, old, out, cfg, work, revision):
    rows, xs, dims, ds, classes, protocol = inputs(old, cfg, work)
    identity = dict(pilot=protocol, revision=revision)
    if mode == "run":
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "protocol.json").exists():
            check(not any(out.iterdir()), "Unidentified output directory")
            pilot.write(out / "protocol.json", identity)
    if out.exists():
        check(read(out / "protocol.json") == identity, "Run version changed")
    missing = []
    for route in ROUTES:
        name = "_".join(route)
        folder = out / name
        if route in rows:
            print("Pilot", name)
        elif folder.exists():
            rows[route] = verify(folder, name, route, cfg)
            print("Completed", name)
        else:
            missing.append(route)
            print("Pending", name)
    print("Verified pilot and seed pairing. Remaining assignments:", len(missing), flush=True)
    if mode == "plan":
        return
    for route in missing:
        name = "_".join(route)
        # Keep interrupted attempts separate. Only publish a verified directory.
        tmp = Path(mkdtemp(prefix=".partial-" + name + "-", dir=out))
        pilot.train(name, list(route), xs, dims, cfg, ds, classes, tmp)
        rows[route] = verify(tmp, name, route, cfg)
        tmp.rename(out / name)
    ordered = [rows[r] for r in ROUTES]
    if (out / "complete.json").exists():
        check(read(out / "complete.json") == ordered, "Prior summary differs")
    with (out / "results.tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ordered[0]))
        writer.writeheader()
        writer.writerows(ordered)
    (out / "results.tmp").replace(out / "results.csv")
    pilot.write(out / "complete.tmp", ordered)
    (out / "complete.tmp").replace(out / "complete.json")
    print((out / "results.csv").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "run"])
    parser.add_argument("--seed", required=True, type=int, choices=[42, 43, 44])
    args = parser.parse_args()
    torch.set_num_threads(1)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=pilot.ROOT,
                                       text=True).strip()
    old = ROOT / "har_order_1000" / str(args.seed)
    out = ROOT / "har_routes_1000" / str(args.seed)
    with TemporaryDirectory() as name:
        work = Path(name)
        cfg = pilot.ExperimentConfig(dataset="har", architecture="mlp", max_samples=1000,
                                     sample_strategy="random", seed=args.seed, batch_size=64,
                                     pre_epochs=10, con_epochs=15, output_dir=work, checkpoint_dir=work)
        compare(args.mode, old, out, cfg, work, revision)


if __name__ == "__main__":
    main()
