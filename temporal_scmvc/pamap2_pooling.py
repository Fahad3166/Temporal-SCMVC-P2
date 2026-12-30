"""One exploratory PAMAP2 draw. Keep the controlled runner and outputs separate."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import sklearn
import torch
from torch import nn

from loss2 import ContrastiveLoss
from network_controlled import ControlledSCMVC
from temporal_configs import ExperimentConfig
from temporal_data import load_temporal_data
from temporal_engine import setup_seed, pretrain, contrastive_train, evaluate_model

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")
CASES = [("mlp", "flat")] + [(family, mode) for family in ("lstm", "tcn")
                             for mode in ("global", "halves", "sorted")]
KEYS = ("acc", "nmi", "ari", "pur")


def pool(x, mode):
    """x has shape (batch, time, channels). Both halves have equal size."""
    if mode == "pyramid":
        if x.size(1) % 2:
            raise ValueError("Expected even steps")
        return torch.cat([pool(part, "global") for part in (x, *x.chunk(2, 1))], 1)
    if mode == "global":
        return torch.cat((x.mean(1), x.max(1).values), 1)
    if mode not in ("halves", "sorted") or x.size(1) % 2:
        raise ValueError("Expected halves or sorted with an even number of steps")
    a, b = [part.mean(1) for part in x.chunk(2, 1)]
    if mode == "sorted":
        a, b = torch.minimum(a, b), torch.maximum(a, b)
    return torch.cat((a, b), 1)


class SplitEncoder(nn.Module):
    def __init__(self, encoder, family, mode):
        super().__init__()
        self.family, self.mode = family, mode
        setattr(self, family, getattr(encoder, family))
        self.projection = encoder.projection
        if mode == "pyramid":
            old = self.projection[0]
            # Start with exactly the global pathway and let local weights learn.
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                wider = nn.Linear(3 * old.in_features, old.out_features)
                wider.weight.zero_()
                wider.weight[:, :old.in_features].copy_(old.weight)
                wider.bias.copy_(old.bias)
                self.projection[0] = wider

    def forward(self, x):
        if self.family == "lstm":
            h, _ = self.lstm(x)
        else:
            h = self.tcn(x.transpose(1, 2)).transpose(1, 2)
        z = self.projection(pool(h, self.mode))
        return torch.nan_to_num(z.clamp(-10, 10), nan=0., posinf=10., neginf=-10.)


def build(cfg, dims, family, mode):
    setup_seed(cfg.seed)
    model = ControlledSCMVC(family, cfg.window_size, dims, cfg.feature_dim, cfg.high_feature_dim)
    if mode in ("halves", "sorted", "pyramid"):
        model.encoders = nn.ModuleList(SplitEncoder(e, family, mode) for e in model.encoders)
    return model


def train(cfg, ds, dims, classes, family, mode, folder):
    start = perf_counter()
    model = build(cfg, dims, family, mode)
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(cfg.seed), drop_last=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    loss = ContrastiveLoss(cfg.batch_size, cfg.temperature, CPU).to(CPU)
    history = []
    for phase, count in (("pre", cfg.pre_epochs), ("joint", cfg.con_epochs)):
        if phase == "joint":
            for group in opt.param_groups:
                group["lr"] *= 0.3
        for epoch in range(1, count + 1):
            stats = (pretrain(model, loader, opt, len(dims), CPU, epoch) if phase == "pre"
                     else contrastive_train(model, loader, opt, loss, len(dims), CPU, epoch))
            if (stats["successful_batches"] != len(loader) or stats["skipped_batches"]
                    or not np.isfinite(stats["loss"])):
                raise RuntimeError(stats)
            history.append(dict(stats, phase=phase, epoch=epoch))
    final = evaluate_model(model, CPU, ds, len(dims), len(ds), classes, cfg.con_epochs,
                           cfg.seed, eval_batch_size=64)
    torch.save(model.state_dict(), folder / "final.pth")
    row = dict(seed=cfg.seed, family=family, pooling=mode,
               parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
               seconds=perf_counter()-start, **final)
    save(folder / "record.json", dict(row=row, history=history))
    return row


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def run(cfg, ds, dims, classes, folder, identity):
    protocol = folder / "protocol.json"
    if not protocol.exists():
        if any(p.name != "indices" for p in folder.iterdir()):
            raise RuntimeError("Unidentified prior files")
        save(protocol, identity)
    if json.loads(protocol.read_text()) != identity:
        raise RuntimeError("Protocol or data changed")
    rows = []
    pyramid = identity.get("study") == "tcn_pyramid"
    cases = [("tcn", "global"), ("tcn", "pyramid")] if pyramid else CASES
    for family, mode in cases:
        dest = folder / (family + "_" + mode)
        if not dest.exists():
            print("Training", dest.name, flush=True)
            tmp = Path(mkdtemp(prefix=".partial-" + dest.name + "-", dir=folder))
            train(cfg, ds, dims, classes, family, mode, tmp)
            tmp.rename(dest)
        record = json.loads((dest / "record.json").read_text())
        r = record["row"]
        if ((r["seed"], r["family"], r["pooling"], r["epoch"]) !=
                (cfg.seed, family, mode, cfg.con_epochs)
                or len(record["history"]) != cfg.pre_epochs + cfg.con_epochs
                or not all(np.isfinite(r[k]) for k in KEYS)
                or not (dest / "final.pth").stat().st_size):
            raise RuntimeError(dest)
        rows.append(r)
    if pyramid and rows[1]["parameters"] <= rows[0]["parameters"]:
        raise RuntimeError("Missing local projection weights")
    for family in (() if pyramid else ("lstm", "tcn")):
        if len({r["parameters"] for r in rows if r["family"] == family}) != 1:
            raise RuntimeError("Parameter counts changed")
    with (folder / "results.tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / "results.tmp").replace(folder / "results.csv")
    save(folder / "complete.json", rows)
    print((folder / "results.csv").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=[42, 43, 44])
    parser.add_argument("--tcn-pyramid", action="store_true",
                        help="Run only global and two-level pyramid TCNs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    study = "pamap2_tcn_pyramid_1000" if args.tcn_pyramid else "pamap2_pooling_1000"
    out = ROOT / "p2_results" / study / str(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig(dataset="pamap2", condition="baseline", seed=args.seed,
        architecture="mlp", max_samples=1000, sample_strategy="random", batch_size=64,
        pre_epochs=10, con_epochs=15, output_dir=out, checkpoint_dir=out)
    setup_seed(cfg.seed)
    ds, dims, views, n, classes = load_temporal_data(cfg)
    if (list(dims), views, n, classes, cfg.window_size, cfg.stride) != ([1,17,17,17],4,1000,12,50,25):
        raise ValueError("Unexpected PAMAP2 sample")
    index, = (out / "indices").glob("*.npz")
    digest = hashlib.sha256()
    with np.load(index, allow_pickle=False) as data:
        expected = np.random.default_rng(cfg.seed).choice(77506, 1000, replace=False)
        np.testing.assert_array_equal(data["sampled_indices"], expected)
        for key in ("sampled_indices", "labels", "window_starts", "subject_ids"):
            digest.update(data[key].tobytes())
    for x, d in zip(ds.views, dims):
        if x.shape != (1000, 50, d) or not np.isfinite(x).all():
            raise ValueError("Invalid input view")
        digest.update(np.asarray(x).tobytes())
    identity = dict(seed=args.seed, data_sha256=digest.hexdigest(), threads=1,
        samples=1000, pre=10, joint=15, batch=64, condition="baseline",
        revision=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip(),
        python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
        sklearn=sklearn.__version__)
    if args.tcn_pyramid:
        identity["study"] = "tcn_pyramid"
    run(cfg, ds, dims, classes, out, identity)


if __name__ == "__main__":
    main()
