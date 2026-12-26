"""Test an encoder-only comparison on synthetic windows before training."""
import csv
import sys
from pathlib import Path

import torch
from network_controlled import ControlledSCMVC

ROOT = Path(__file__).resolve().parents[1]


def count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def check(name, steps, dims):
    generator = torch.Generator().manual_seed(42)
    xs = [torch.randn(4, steps, d, generator=generator) for d in dims]
    shared = {}
    for kind in ("MLP", "TCN", "LSTM"):
        torch.manual_seed(42)
        model = ControlledSCMVC(kind.lower(), steps, dims)
        state = {k: v for k, v in model.state_dict().items() if not k.startswith("encoders.")}
        if kind == "MLP":
            shared = state
        if state.keys() != shared.keys() or any(not torch.equal(v, shared[k])
                                                for k, v in state.items()):
            raise AssertionError(f"{name} {kind}: shared parameters differ")
        model.train()
        recon, zs, rs, fused = model(xs)
        if not len(recon) == len(zs) == len(rs) == len(xs):
            raise AssertionError("Wrong number of views")
        if fused.shape != (4, 20):
            raise AssertionError("Wrong fusion shape")
        loss = 0
        for x, xr, z, r in zip(xs, recon, zs, rs):
            if xr.shape != x.shape or z.shape != (4, 64) or r.shape != (4, 20):
                raise AssertionError(f"{name} {kind}: unexpected output shape")
            loss = loss + (xr - x).square().mean()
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
