# Trainable parameter audit

These measurements come from a local run of NetworkTemporalRouted. The model source was pending synchronization with GitHub at the time of this audit. No training or evaluation was performed.

Each dataset uses either TCN for every view or LSTM for every view. Use feature_dim=64, high_feature_dim=20 and CPU. The CSV lists the actual sequence length and channel counts in view order. Count each module's trainable parameters with `sum(p.numel() for p in module.parameters() if p.requires_grad)`. The four components are encoders, decoders, feature_fusion_module and common_information_module. Each row sums to the independently reported full model count.

Within each dataset, the encoder accounts for the entire difference in parameter counts. The TCN to LSTM total ratios are 3.38 (HAR), 3.37 (MHEALTH), 3.04 (PAMAP2) and 3.11 (WISDM). Equal latent dimensions leave a capacity difference. These counts apply to the routed implementation with uniform assignments only.
