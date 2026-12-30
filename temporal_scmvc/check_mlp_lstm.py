"""Offline checks for the one-LSTM pilot, without loading a dataset."""
import torch
from pilot_mlp_lstm import SHAPES, ExperimentConfig, build, mixed, choose, batches


def check():
    torch.set_num_threads(1)
    assert choose([[[1, 0], [1, 1]], [[-1, 1], [1, 1]]]) == "mlp"
    assert choose([[[1, 1], [4, 1]], [[2, 1], [2, 1]]]) == "view_1"
    assert choose([[[1, 1], [1, 1]]] * 3) == "view_0"
    for dataset, (steps, dims) in SHAPES.items():
        cfg = ExperimentConfig(dataset=dataset, architecture="mlp", seed=42, batch_size=64)
        n = len(dims)
        xs = [torch.randn(4, steps, d) for d in dims]
        fixed = [build([f] * n, dims, cfg).eval() for f in ("mlp", "lstm")]
        latents = [[z.detach() for z in m(xs)[1]] for m in fixed]
        for position in range(n):
            model = mixed(position, dims, cfg).eval()
            for name, value in model.state_dict().items():
                if not name.startswith("encoders."):
                    assert torch.equal(value, fixed[0].state_dict()[name])
            recon, zs, rs, fusion = model(xs)
            for i, z in enumerate(zs):
                assert torch.equal(z, latents[int(i == position)][i])
                assert recon[i].shape == xs[i].shape
            sum(t.square().mean() for t in recon + zs + rs + [fusion]).backward()
            for enc in model.encoders:
                assert all(p.grad is not None and torch.isfinite(p.grad).all()
                           for p in enc.parameters())
                assert any(p.grad.abs().sum() > 0 for p in enc.parameters())
            del model, recon, zs, rs, fusion, z, enc
        print(dataset, "PASS")
    data = [torch.arange(1000)]
    a, b = batches(data, cfg), batches(data, cfg)
    for _ in range(25):
        assert len(a) == len(b) == 15
        for first, second in zip(list(a), list(b)):
            assert torch.equal(first[2], second[2])
    print("PASS: decisions, fixed and mixed outputs, shared weights, gradients and batch order")


if __name__ == "__main__":
    check()
