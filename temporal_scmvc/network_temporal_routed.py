
import torch
import torch.nn as nn
import torch.nn.functional as F

from network_temporal_tcn import TCNEncoder, TCNDecoder
from network_temporal_lstm import LSTMEncoder, LSTMDecoder


# ============================================================
# SAFE NORMALIZATION
# ============================================================

def safe_l2_normalize(x, dim=1, eps=1e-8):
    x = torch.nan_to_num(
        x,
        nan=0.0,
        posinf=10.0,
        neginf=-10.0
    )

    x = torch.clamp(x, -10.0, 10.0)

    return F.normalize(
        x,
        p=2,
        dim=dim,
        eps=eps
    )


# ============================================================
# WEIGHT INITIALIZATION
# ============================================================

def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Conv1d)):
        nn.init.xavier_uniform_(m.weight)

        if m.bias is not None:
            nn.init.zeros_(m.bias)


# ============================================================
# ROUTED TEMPORAL NETWORK
# ============================================================

class NetworkTemporalRouted(nn.Module):

    def __init__(
        self,
        view,
        input_size,
        feature_dim,
        high_feature_dim,
        device,
        seq_len,
        routing_list
    ):
        super(NetworkTemporalRouted, self).__init__()

        # ----------------------------------------------------
        # Validate configuration
        # ----------------------------------------------------

        if len(routing_list) != view:
            raise ValueError(
                f"routing_list has {len(routing_list)} entries, "
                f"but the dataset has {view} views."
            )

        if len(input_size) != view:
            raise ValueError(
                f"input_size has {len(input_size)} entries, "
                f"but the dataset has {view} views."
            )

        invalid_routes = [
            route for route in routing_list
            if route not in ("TCN", "LSTM")
        ]

        if invalid_routes:
            raise ValueError(
                f"Invalid routing assignments: {invalid_routes}. "
                "Expected only 'TCN' or 'LSTM'."
            )

        self.view = view
        self.routing_list = tuple(routing_list)
        self.device = device
        self.feature_dim = feature_dim
        self.high_feature_dim = high_feature_dim
        self.seq_len = seq_len
        self.input_size = input_size

        # ----------------------------------------------------
        # Per-view temporal encoders and decoders
        # ----------------------------------------------------

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for v in range(view):

            if self.routing_list[v] == "TCN":

                encoder = TCNEncoder(
                    input_dim=input_size[v],
                    feature_dim=feature_dim,
                    seq_len=seq_len
                )

                decoder = TCNDecoder(
                    output_dim=input_size[v],
                    feature_dim=feature_dim,
                    seq_len=seq_len
                )

            else:  # LSTM

                encoder = LSTMEncoder(
                    input_dim=input_size[v],
                    feature_dim=feature_dim
                )

                decoder = LSTMDecoder(
                    output_dim=input_size[v],
                    feature_dim=feature_dim,
                    seq_len=seq_len
                )

            self.encoders.append(encoder.to(device))
            self.decoders.append(decoder.to(device))

        # ----------------------------------------------------
        # Shared SCMVC feature-fusion module
        # Identical architecture to NetworkTemporal
        # ----------------------------------------------------

        self.feature_fusion_module = nn.Sequential(

            nn.Linear(view * feature_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),

            nn.Linear(128, high_feature_dim)
        )

        # ----------------------------------------------------
        # Shared SCMVC common-information module
        # Identical architecture to NetworkTemporal
        # ----------------------------------------------------

        self.common_information_module = nn.Sequential(

            nn.Linear(feature_dim, high_feature_dim),
            nn.LayerNorm(high_feature_dim)
        )

        # ----------------------------------------------------
        # Initialize shared modules only.
        #
        # TCN/LSTM components retain their own initialization.
        # ----------------------------------------------------

        self.feature_fusion_module.apply(init_weights)
        self.common_information_module.apply(init_weights)

    # ========================================================
    # FEATURE FUSION
    # ========================================================

    def feature_fusion(self, zs, zs_gradient=True):

        if zs_gradient:
            fusion_input = torch.cat(zs, dim=1)
        else:
            fusion_input = torch.cat(zs, dim=1).detach()

        fusion_input = torch.nan_to_num(
            fusion_input,
            nan=0.0,
            posinf=10.0,
            neginf=-10.0
        )

        fusion_input = torch.clamp(
            fusion_input,
            -10.0,
            10.0
        )

        H = self.feature_fusion_module(fusion_input)

        H = torch.tanh(H)

        H = safe_l2_normalize(H, dim=1)

        return H

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(self, xs, zs_gradient=True):

        if len(xs) != self.view:
            raise ValueError(
                f"Received {len(xs)} input views, "
                f"but the model expects {self.view}."
            )

        rs = []
        xrs = []
        zs = []

        for v in range(self.view):

            # Per-view temporal encoding
            z = self.encoders[v](xs[v])

            # Reconstruction from original latent
            xr = self.decoders[v](z)

            # Common-information projection
            r = self.common_information_module(z)

            # Normalize latent representations
            z = safe_l2_normalize(z, dim=1)
            r = safe_l2_normalize(r, dim=1)

            zs.append(z)
            rs.append(r)
            xrs.append(xr)

        # Shared SCMVC feature fusion
        H = self.feature_fusion(zs, zs_gradient)

        return xrs, zs, rs, H