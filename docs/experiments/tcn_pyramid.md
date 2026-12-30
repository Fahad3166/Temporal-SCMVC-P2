# Secondary PAMAP2 pooling pilot

Run this only after the current training job finishes. Use the p2/pamap2-pooling branch. Keep the --tcn-pyramid flag because omitting it runs the original seven cases.

```sh
python temporal_scmvc/check_pamap2_pooling.py
caffeinate -i python -u temporal_scmvc/pamap2_pooling.py --seed 42 --tcn-pyramid
```

Run seeds 42, 43 and 44 separately. Each uses 1,000 random baseline windows, one CPU thread, batch size 64, 10 reconstruction and 15 joint epochs. Compare only the final epoch on paired samples. Results go to p2_results/pamap2_tcn_pyramid_1000 under each seed. Completed cases can be reused with the same revision and data.

Both encoders compute the global mean and maximum of the TCN activations. The pyramid adds the same statistics separately for steps 1–25 and 26–50, in order. New projection columns start at zero to match the initial global mapping. The pyramid raises trainable parameters from 12,270,736 to 13,319,312, so any improvement could also reflect capacity. It retains all temporal convolutions. This experiment tests whether preserving coarse position helps and does not test removal of pooling or acceleration.

Report paired ACC, NMI, purity and ARI, individual runtimes and parameter counts. Keep this exploratory. Consider a larger comparison only if all three mean gains in ACC, NMI and purity are positive, ACC improves on at least two seeds, and the gain merits the measured cost relative to faster controls. No larger job starts automatically.
