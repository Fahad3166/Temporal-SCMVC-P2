"""Test an encoder-only comparison on synthetic windows before training."""
import csv
import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn

from network_temporal_lstm import LSTMEncoder
from network_temporal_tcn import TCNEncoder

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("original_scmvc", ROOT / "network.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


def build(kind, steps, dims):
    # Build the same original model first so the shared layers start identically.
    torch.manual_seed(42)
    model = original.Network(len(dims), [steps * d for d in dims], 64, 20, "cpu")
    if kind == "TCN":
        model.encoders = nn.ModuleList(TCNEncoder(d, 64, steps) for d in dims)
    elif kind == "LSTM":
        model.encoders = nn.ModuleList(LSTMEncoder(d, 64) for d in dims)
    elif kind != "MLP":
        raise ValueError(kind)
    return model


def count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def check(name, steps, dims):
    generator = torch.Generator().manual_seed(42)
    xs = [torch.randn(4, steps, d, generator=generator) for d in dims]
    shared = {}
    for kind in ("MLP", "TCN", "LSTM"):
        model = build(kind, steps, dims)
        state = {k: v for k, v in model.state_dict().items() if not k.startswith("encoders.")}
        if kind == "MLP":
            shared = state
        if state.keys() != shared.keys() or any(not torch.equal(v, shared[k])
                                                for k, v in state.items()):
            raise AssertionError(f"{name} {kind}: shared parameters differ")
        inputs = [x.flatten(1) for x in xs] if kind == "MLP" else xs
        model.train()
        recon, zs, rs, fused = model(inputs)
        if not len(recon) == len(zs) == len(rs) == len(xs):
            raise AssertionError("Wrong number of views")
        if fused.shape != (4, 20):
            raise AssertionError("Wrong fusion shape")
        loss = 0
        for x, xr, z, r in zip(xs, recon, zs, rs):
            if xr.shape != x.flatten(1).shape or z.shape != (4, 64) or r.shape != (4, 20):
                raise AssertionError(f"{name} {kind}: unexpected output shape")
            loss = loss + (xr.reshape_as(x) - x).square().mean()
        if not all(torch.isfinite(t).all() for t in recon + zs + rs + [fused]):
            raise AssertionError("Nonfinite output")
        # Exercise all branches without running a clustering experiment.
        (loss + fused[:, 0].mean() + sum(r[:, 0].mean() for r in rs)).backward()
        for key, p in model.named_parameters():
            if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all()):
                raise AssertionError(f"{name} {kind}: missing or nonfinite gradient for {key}")
        yield [name, kind, steps, count(model.encoders), count(model.decoders),
               count(model.feature_fusion_module), count(model.common_information_module),
               count(model)]


def main():
    torch.set_num_threads(1)
    results = []
    with (ROOT / "docs/experiments/parameter_counts/counts.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["model"] == "TCN":
                dims = [int(d) for d in row["channels"].split("+")]
                results.extend(check(row["dataset"], int(row["sequence_length"]), dims))
    if len(results) != 12:
        raise AssertionError("Expected three models for each of four datasets")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["dataset", "model", "steps", "encoder", "decoder", "fusion", "common", "total"])
    writer.writerows(results)


if __name__ == "__main__":
    main()
