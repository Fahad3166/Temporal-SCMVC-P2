"""Exploratory test of shuffle sensitivity. Does not fit or evaluate clusters."""
import argparse
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from pilot_mlp_lstm import (ExperimentConfig, choose, load_temporal_data,
                            select, setup_seed)


def sensitivity(route):
    # Enumerate ordered resamples with replacement from each four-drop panel.
    a = np.asarray(route["scores"], dtype=float)
    if choose(a) != route["selected"]:
        raise ValueError("Inconsistent recorded selection")
    panels = {(r["view"], r["half"]): r for r in route["details"]}
    if len(panels) != 2 * len(a) or len(route["details"]) != len(panels):
        raise ValueError("Missing or repeated panel")
    priorities = sorted(range(len(a)), key=lambda v: -min(a[v, :, 0]))
    remaining = 1.
    probabilities = {}
    for v in priorities:
        eligible = float(min(a[v, :, 0]) > 0)
        for h in range(2):
            row = panels[v, h]
            drops = row["drops"]
            if len(drops) != 4 or not np.isfinite(drops).all():
                raise ValueError("Expected four finite drops")
            np.testing.assert_allclose(a[v, h], [row["lstm"] - row["mlp"],
                                                   np.mean(drops)], atol=1e-12)
            means = np.mean(list(itertools.product(drops, repeat=4)), axis=1)
            eligible *= float(np.mean(means > 0))
        probabilities["view_" + str(v)] = remaining * eligible
        remaining *= 1. - eligible
    probabilities["mlp"] = remaining
    return probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=[42, 43, 44])
    parser.add_argument("--routing", type=Path, help="Reuse a matching saved HAR routing.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.routing:
        route = json.loads(args.routing.read_text())
    else:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            cfg = ExperimentConfig(dataset="har", architecture="mlp", condition="baseline",
                                   seed=args.seed, max_samples=1000, sample_strategy="random",
                                   batch_size=64, pre_epochs=10, con_epochs=15,
                                   output_dir=out, checkpoint_dir=out)
            setup_seed(cfg.seed)
            ds, dims, n, size, _ = load_temporal_data(cfg)
            if (n, size, list(dims)) != (3, 1000, [3, 3, 3]):
                raise ValueError("Unexpected HAR layout")
            route = select([torch.as_tensor(x, dtype=torch.float32)
                            for x in ds.views], dims, cfg, out)
    scores = np.array(route["scores"])
    probs = sensitivity(route)
    scores[:, :, 1] = 1.
    print(json.dumps(dict(seed=args.seed, selected=route["selected"],
                          clean_only=choose(scores), resampled=probs,
                          scores=route["scores"]), allow_nan=False))


if __name__ == "__main__":
    main()
