"""Offline checks with synthetic PAMAP2 shapes. No experiment files are touched."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from dataloader_pamap_temporal import PAMAP2TemporalDataset
from pamap2_pooling import ExperimentConfig, build, pool, run


def check():
    torch.set_num_threads(1)
    x = torch.arange(50.).view(1, 50, 1)
    swapped = x.roll(25, 1)
    for mode in ("global", "sorted"):
        assert torch.equal(pool(x, mode), pool(swapped, mode))
    assert pool(x, "halves").tolist() == [[12., 37.]]
    assert pool(swapped, "halves").tolist() == [[37., 12.]]
    dims = [1, 17, 17, 17]
    rng = np.random.default_rng(42)
    views = [rng.normal(size=(64,50,d)).astype(np.float32) for d in dims]
    ds = PAMAP2TemporalDataset(views, np.arange(64) % 12)
    with TemporaryDirectory() as name:
        folder = Path(name)
        cfg = ExperimentConfig(dataset="pamap2", architecture="mlp", batch_size=64,
            seed=42, max_samples=64, pre_epochs=1, con_epochs=1,
            output_dir=folder, checkpoint_dir=folder)
        for family in ("lstm", "tcn"):
            state = build(cfg, dims, family, "global").state_dict()
            for mode in ("halves", "sorted"):
                model = build(cfg, dims, family, mode)
                assert state.keys() == model.state_dict().keys()
                for key, tensor in model.state_dict().items():
                    assert torch.equal(tensor, state[key])
                xs = [torch.from_numpy(v[:4]) for v in views]
                recon, _, _, h = model(xs)
                assert torch.isfinite(h).all()
                sum(t.square().mean() for t in recon).backward()
                for enc in model.encoders:
                    assert any(p.grad is not None and p.grad.abs().sum() > 0
                               for p in getattr(enc, family).parameters())
        args = (cfg, ds, dims, 12, folder, {"synthetic": True})
        run(*args)
        rows = json.loads((folder / "complete.json").read_text())
        assert len(rows) == 7
        run(*args)
        assert rows == json.loads((folder / "complete.json").read_text())
    print("PASS: pooling, initialization, gradients, seven short runs and reuse")


if __name__ == "__main__":
    check()
