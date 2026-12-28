"""Plan, time or run the fixed SCMVC encoder comparison."""
import argparse
import csv
import json
import platform
import subprocess
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from itertools import product
from pathlib import Path
from time import perf_counter

from temporal_configs import ExperimentConfig

ROOT = Path(__file__).resolve().parents[1]
POOLS = {"har": 7352, "mhealth": 13492, "pamap2": 77506, "wisdm": 5734}
MODELS = ("mlp", "tcn", "lstm")


def config_for(folder, name, seed, model, timing):
    return ExperimentConfig(
        dataset=name, seed=seed, architecture=model, condition="baseline",
        max_samples=5000, sample_strategy="random", wisdm_max_files_per_view=20,
        batch_size=64, pre_epochs=1 if timing else 30, con_epochs=1 if timing else 50,
        output_dir=folder, checkpoint_dir=folder / "checkpoints",
    )


def validate(result, cfg):
    import numpy as np

    for key, epochs in [("pretraining_history", cfg.pre_epochs),
                        ("contrastive_history", cfg.con_epochs)]:
        rows = result[key]
        if len(rows) != epochs or any(
            r["successful_batches"] != 78 or r["skipped_batches"] or not np.isfinite(r["loss"])
            for r in rows
        ):
            raise RuntimeError(f"Incomplete training in {key}")
    if not result["checkpoint_path"].stat().st_size:
        raise RuntimeError("Empty checkpoint")
    with result["results_path"].open() as stream:
        scores = list(csv.DictReader(stream))
    if [int(r["epoch"]) for r in scores] != list(range(1, cfg.con_epochs + 1)):
        raise RuntimeError("Incomplete history")
    if result["final_results"] != {k: float(v) for k, v in scores[-1].items()}:
        raise RuntimeError("Final scores differ from the last CSV row")
    archive, = (cfg.output_path / "indices").glob("*.npz")
    with np.load(archive, allow_pickle=False) as data:
        pool = POOLS[cfg.dataset]
        settings = json.loads(data["index_config_json"].item())
        if settings["extra"]["total_windows"] != pool:
            raise RuntimeError(f"Unexpected window pool for {cfg.dataset}")
        expected = np.random.default_rng(cfg.seed).choice(pool, 5000, replace=False)
        np.testing.assert_array_equal(data["sampled_indices"], expected)
        return dict(subjects=int(np.unique(data["subject_ids"]).size),
                    classes=int(np.unique(data["labels"]).size), archive=archive.name)


def execute(cfg, revision):
    import numpy as np
    import sklearn
    import torch
    from temporal_engine import get_device, run_temporal_experiment

    folder = cfg.output_path
    done = folder / "complete.json"
    identity = dict(config=asdict(cfg), revision=revision, device=str(get_device()),
                    python=platform.python_version(), torch=str(torch.__version__),
                    numpy=np.__version__, sklearn=sklearn.__version__,
                    threads=torch.get_num_threads())
    if done.exists():
        record = json.loads(done.read_text())
        paths = [folder / p for p in record["files"]]
        if record["identity"] != identity or not all(p.is_file() and p.stat().st_size for p in paths):
            raise RuntimeError(f"Run settings or files changed in {folder}")
        print(f"Already complete: {folder}", file=sys.stderr)
        return record
    if folder.exists():
        raise RuntimeError(f"Unfinished run preserved at {folder}. Inspect the log before retrying.")
    folder.mkdir(parents=True, exist_ok=False)
    shared = folder.parent / "indices"
    shared.mkdir(exist_ok=True)
    (folder / "indices").symlink_to("../indices", target_is_directory=True)
    (folder / "run.json").write_text(json.dumps(dict(identity, command=sys.argv), indent=2))
    print(f"Starting {folder} (see run.log)", file=sys.stderr, flush=True)
    with (folder / "run.log").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            start = perf_counter()
            result = run_temporal_experiment(cfg)
            elapsed = perf_counter() - start
            sample = validate(result, cfg)
            files = [str(result[k].relative_to(folder)) for k in ("results_path", "checkpoint_path")]
            files.append("indices/" + sample["archive"])
            record = dict(identity=identity, files=files, sample=sample, seconds=elapsed,
                          pre=result["pre_seconds"], joint=result["joint_seconds"],
                          final=result["final_results"])
            tmp = folder / "complete.tmp"
            tmp.write_text(json.dumps(record, indent=2, allow_nan=False))
            tmp.rename(done)
        except BaseException:
            traceback.print_exc()
            raise
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "time", "full"], nargs="?", default="plan")
    parser.add_argument("--dataset", choices=list(POOLS))
    parser.add_argument("--seed", type=int, choices=range(42, 47),
                        help="Run MLP, TCN and LSTM for one dataset and seed, then exit.")
    parser.add_argument("--threads", type=int, choices=(1, 2, 4), default=1,
                        help="PyTorch CPU threads per model (default 1).")
    parser.add_argument("--root", type=Path, default=ROOT / "p2_results" / "controlled_v1")
    args = parser.parse_args()
    if args.mode == "full" and (args.dataset is None or args.seed is None):
        parser.error("full requires both --dataset and --seed")
    if args.seed is not None and args.dataset is None:
        parser.error("--seed requires --dataset")
    if args.mode == "time" and args.dataset is None:
        parser.error("time requires --dataset")
    names = [args.dataset] if args.dataset else list(POOLS)
    timing = args.mode == "time"
    seeds = [args.seed] if args.seed is not None else range(42, 47)
    if timing and args.seed is None:
        seeds = [42]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.mode == "plan":
        writer.writerow(["dataset", "seed", "model", "samples", "steps", "pre", "joint", "threads"])
    else:
        import torch
        torch.set_num_threads(args.threads)
        print(f"PyTorch CPU threads: {torch.get_num_threads()}", file=sys.stderr)
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        writer.writerow(["dataset", "seed", "model", "seconds", "pre_s", "joint_s", "subjects", "classes"])
    estimate = 0.0
    for name, seed, model in product(names, seeds, MODELS):
        base = args.root.resolve() / args.mode
        if timing:
            base = base / f"threads_{args.threads}"
        folder = base / name / str(seed) / model
        cfg = config_for(folder, name, seed, model, timing)
        if args.mode == "plan":
            writer.writerow([name, seed, model, cfg.max_samples, cfg.window_size,
                             cfg.pre_epochs, cfg.con_epochs, args.threads])
            continue
        r = execute(cfg, revision)
        writer.writerow([name, seed, model, round(r["seconds"], 3), round(r["pre"], 3),
                         round(r["joint"], 3), r["sample"]["subjects"], r["sample"]["classes"]])
        sys.stdout.flush()
        estimate += 5 * (r["seconds"] + 29 * r["pre"] + 49 * r["joint"])
    if timing:
        print(f"Estimated hours for five seeds on {', '.join(names)}: {estimate / 3600:.2f}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
