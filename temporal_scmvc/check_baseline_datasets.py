"""Exercise each controlled model with real data and an incomplete evaluation batch."""
import csv
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import metric
from temporal_configs import ExperimentConfig
from temporal_engine import run_temporal_experiment


def check_run(name, kind, root):
    config = ExperimentConfig(dataset=name, architecture=kind, seed=42, max_samples=129,
                              sample_strategy="random", wisdm_max_files_per_view=20,
                              batch_size=64, pre_epochs=1, con_epochs=1,
                              output_dir=root, checkpoint_dir=root / "checkpoints")
    fits = []
    calls = []
    original = metric.KMeans.fit_predict

    def track_fit(estimator, features):
        fits.append(features.copy())
        return original(estimator, features)

    def verify(model, device, dataset, view, size, classes, **kwargs):
        if kwargs.get("eval_batch_size") != 64 or size != 129:
            raise AssertionError("Expected 129 windows and evaluation batches of 64")
        hook = model.register_forward_pre_hook(
            lambda module, args: calls.append(len(args[0][0])))
        try:
            scores = metric.valid(model, device, dataset, view, size, classes, **kwargs)
        finally:
            hook.remove()
        if calls != [64, 64, 1] or len(fits) != 1 or fits[0].shape != (129, 20):
            raise AssertionError(f"Unexpected forward passes or clustering fits: {calls}")
        # Compare the inputs to K-means, since tiny changes can affect a tied fit.
        kwargs["eval_batch_size"] = None
        metric.valid(model, device, dataset, view, size, classes, **kwargs)
        if len(fits) != 2:
            raise AssertionError("Expected one reference fit")
        np.testing.assert_allclose(fits[0], fits[1], rtol=1e-4, atol=1e-5)
        return scores

    with patch.object(metric.KMeans, "fit_predict", track_fit), patch("temporal_engine.valid", verify):
        result = run_temporal_experiment(config)
    for key in ("pretraining_history", "contrastive_history"):
        epoch, = result[key]
        if epoch["successful_batches"] != 2 or epoch["skipped_batches"]:
            raise AssertionError(epoch)
    for key in ("checkpoint_path", "results_path"):
        path = result[key]
        if not path.name.startswith(kind + "_") or not path.stat().st_size:
            raise AssertionError(path)
    if len(list((root / "indices").glob("*.npz"))) != 1:
        raise AssertionError("Expected a single shared index archive")
    return [name, kind, 129, 2, 2, len(calls), float(np.max(np.abs(fits[0] - fits[1])))]


def main():
    torch.set_num_threads(1)
    rows = []
    with redirect_stdout(sys.stderr):
        for name in ("har", "mhealth", "pamap2", "wisdm"):
            with TemporaryDirectory() as folder:
                for kind in ("mlp", "tcn", "lstm"):
                    rows.append(check_run(name, kind, Path(folder)))
                    print(f"{name} {kind} passed")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["dataset", "model", "windows", "pretrain_batches", "joint_batches",
                     "evaluation_batches", "max_abs_feature_diff"])
    writer.writerows(rows)


if __name__ == "__main__":
    main()
