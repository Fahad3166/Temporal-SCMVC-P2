"""Use the repository's SCMVC network with one encoder family across views."""
import importlib.util
from pathlib import Path

from torch import nn

from network_temporal_lstm import LSTMEncoder
from network_temporal_tcn import TCNEncoder

path = Path(__file__).resolve().parents[1] / "network.py"
spec = importlib.util.spec_from_file_location("original_scmvc", path)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


class ControlledSCMVC(original.Network):
    def __init__(self, kind, steps, dims, feature_dim=64, high_feature_dim=20):
        # Initialize the original layers first, in the same order for every model.
        super().__init__(len(dims), [steps * d for d in dims],
                         feature_dim, high_feature_dim, "cpu")
        self.kind = kind
        self.shapes = [(steps, d) for d in dims]
        if kind == "tcn":
            self.encoders = nn.ModuleList(TCNEncoder(d, feature_dim, steps) for d in dims)
        elif kind == "lstm":
            self.encoders = nn.ModuleList(LSTMEncoder(d, feature_dim) for d in dims)
        elif kind != "mlp":
            raise ValueError(f"Unknown controlled encoder {kind}")

    def forward(self, xs, zs_gradient=True):
        if len(xs) != self.view or any(tuple(x.shape[1:]) != shape
                                      for x, shape in zip(xs, self.shapes)):
            raise ValueError(f"Expected per-view window shapes {self.shapes}")
        inputs = [x.flatten(1) for x in xs] if self.kind == "mlp" else xs
        recon, zs, rs, fused = super().forward(inputs, zs_gradient)
        return [r.reshape_as(x) for r, x in zip(recon, xs)], zs, rs, fused
