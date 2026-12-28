"""Check the pilot's encoder initialization and input order without training."""
import torch
from network_controlled import ControlledSCMVC
from probe_temporal_order import FAMILIES
from run_har_pilot import batches, build
from temporal_configs import ExperimentConfig
from temporal_engine import setup_seed


def check():
    torch.set_num_threads(1)
    cfg = ExperimentConfig(dataset="har", seed=42, batch_size=64)
    dims = [3] * 3
    xs = [torch.randn(2, 128, 3) for _ in dims]
    reference = {}
    for family in FAMILIES:
        model = build([family] * 3, dims, cfg).eval()
        reference[family] = model.state_dict()
        setup_seed(cfg.seed)
        repeat = ControlledSCMVC(family, cfg.window_size, dims).eval()
        with torch.no_grad():
            assert torch.equal(model(xs)[-1], repeat(xs)[-1])
    for route in [["tcn", "lstm", "tcn"], ["lstm", "tcn", "lstm"]]:
        mixed = build(route, dims, cfg)
        for key, tensor in mixed.state_dict().items():
            if key.startswith("encoders."):
                assert torch.equal(tensor, reference[route[int(key.split(".")[1])]][key])
            else:
                for family in FAMILIES:
                    assert torch.equal(tensor, reference[family][key])
        recon, _, _, h = mixed(xs)
        assert all(x.shape == y.shape for x, y in zip(xs, recon))
        assert torch.isfinite(h).all()
        sum(x.square().mean() for x in recon).backward()
        for encoder in mixed.encoders:
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.parameters())
    a, b = [batches([torch.arange(1000)], cfg) for _ in range(2)]
    for _ in range(25):
        first = torch.cat([i for _, _, i in a])
        second = torch.cat([i for _, _, i in b])
        assert first.unique().numel() == 960 and torch.equal(first, second)
    print("PASS: fixed and mixed encoders, shared layers, gradients and 25 epochs of batch order")


if __name__ == "__main__":
    check()
