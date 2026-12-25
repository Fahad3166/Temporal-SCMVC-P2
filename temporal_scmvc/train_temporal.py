
import argparse

from temporal_configs import ExperimentConfig
from temporal_engine import run_temporal_experiment


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generalized Temporal SCMVC training pipeline"
    )

    # --------------------------------------------------
    # DATASET
    # --------------------------------------------------

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["har", "mhealth", "pamap2", "wisdm"],
    )

    parser.add_argument(
        "--condition",
        type=str,
        default="baseline",
        choices=["baseline", "interp025"],
    )

    # --------------------------------------------------
    # SAMPLING
    # --------------------------------------------------

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--max_samples",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--sample_strategy",
        type=str,
        default="random",
        choices=["stratified", "balanced", "random", "first"],
    )

    parser.add_argument(
        "--selected_view_indices",
        type=int,
        nargs="+",
        default=None,
    )

    # --------------------------------------------------
    # MODEL ARCHITECTURE AND ROUTING
    # --------------------------------------------------

    parser.add_argument(
        "--architecture",
        type=str,
        default="temporal",
        choices=["temporal", "routed"],
        help=(
            "Model architecture: 'temporal' uses the existing "
            "NetworkTemporal model; 'routed' uses per-view "
            "TCN/LSTM encoders."
        ),
    )

    parser.add_argument(
        "--routing_mode",
        type=str,
        default="manual",
        choices=["manual", "adaptive"],
        help=(
            "Routing strategy for the routed architecture. "
            "'manual' uses routing_list; 'adaptive' derives "
            "assignments from input-signal diagnostics."
        ),
    )

    parser.add_argument(
        "--routing_list",
        type=str,
        nargs="+",
        choices=["TCN", "LSTM"],
        default=None,
        help=(
            "Manual encoder assignment, one value per selected view. "
            "Example: --routing_list TCN LSTM TCN LSTM"
        ),
    )

    # --------------------------------------------------
    # TRAINING
    # --------------------------------------------------

    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.0003,
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--pre_epochs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--con_epochs",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--feature_dim",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--high_feature_dim",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
    )

    # --------------------------------------------------
    # TEMPORAL WINDOWING
    # --------------------------------------------------

    parser.add_argument(
        "--window_size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=25,
    )

    # --------------------------------------------------
    # HAR
    # --------------------------------------------------

    parser.add_argument(
        "--har_split",
        type=str,
        default="train",
        choices=["train", "test", "all"],
    )

    parser.add_argument(
        "--har_view_mode",
        type=str,
        default="groups",
        choices=["groups", "channels"],
    )

    # --------------------------------------------------
    # WISDM
    # --------------------------------------------------

    parser.add_argument(
        "--wisdm_max_files_per_view",
        type=int,
        default=5,
    )

    # --------------------------------------------------
    # PAMAP2
    # --------------------------------------------------

    parser.add_argument(
        "--hr_max_gap",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--recording_gap",
        type=float,
        default=0.015,
    )

    # --------------------------------------------------
    # PATHS
    # --------------------------------------------------

    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="./models",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    config_values = vars(args)

    # Convert CLI lists into immutable tuples for the configuration.
    if config_values["selected_view_indices"] is not None:
        config_values["selected_view_indices"] = tuple(
            config_values["selected_view_indices"]
        )

    if config_values["routing_list"] is not None:
        config_values["routing_list"] = tuple(
            config_values["routing_list"]
        )

    # Use the ExperimentConfig default output directory when not supplied.
    if config_values["output_dir"] is None:
        del config_values["output_dir"]

    config = ExperimentConfig(**config_values)

    print("\n========== EXPERIMENT CONFIGURATION ==========")
    for key, value in vars(config).items():
        print(f"{key}: {value}")
    print("==============================================\n")

    run_temporal_experiment(config)


if __name__ == "__main__":
    main()
