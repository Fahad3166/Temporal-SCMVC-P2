"""Run one short HAR training check per encoder. All outputs are temporary."""
import csv
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from temporal_configs import ExperimentConfig
from temporal_engine import run_temporal_experiment


def main():
    torch.set_num_threads(1)
    rows = []
    with TemporaryDirectory() as folder, redirect_stdout(sys.stderr):
        root = Path(folder)
        for kind in ("mlp", "tcn", "lstm"):
            config = ExperimentConfig(dataset="har", architecture=kind, seed=42,
                                      max_samples=64, sample_strategy="random",
                                      batch_size=16, pre_epochs=1, con_epochs=1,
                                      output_dir=root, checkpoint_dir=root / "models")
            result = run_temporal_experiment(config)
            batches = []
            for phase in ("pretraining_history", "contrastive_history"):
                epoch, = result[phase]
                if epoch["successful_batches"] != 4 or epoch["skipped_batches"]:
                    raise AssertionError(f"{kind} {phase}: {epoch}")
                batches.append(epoch["successful_batches"])
            if result["final_results"]["epoch"] != 1:
                raise AssertionError("Unexpected evaluation epoch")
            for key in ("checkpoint_path", "results_path"):
                path = result[key]
                if not path.name.startswith(kind + "_") or not path.stat().st_size:
                    raise AssertionError(f"Unexpected output {path}")
            rows.append([kind, config.window_size, *batches])
        if len(list((root / "indices").glob("*.npz"))) != 1:
            raise AssertionError("Expected one shared HAR sample")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "steps", "pretrain_batches", "contrastive_batches"])
    writer.writerows(rows)


if __name__ == "__main__":
    main()
