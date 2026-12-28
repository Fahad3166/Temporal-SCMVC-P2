
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import math


@dataclass
class ExperimentConfig:
    # --------------------------------------------------
    # DATASET
    # --------------------------------------------------

    dataset: str
    condition: str = "baseline"

    # --------------------------------------------------
    # SAMPLING
    # --------------------------------------------------

    seed: int = 42
    max_samples: Optional[int] = 5000
    sample_strategy: str = "random"
    selected_view_indices: Optional[Tuple[int, ...]] = None

    # --------------------------------------------------
    # MODEL ARCHITECTURE AND ROUTING
    # --------------------------------------------------

    # "temporal": existing NetworkTemporal model
    # "routed": NetworkTemporalRouted model
    # mlp, tcn and lstm share the original SCMVC heads.
    architecture: str = "temporal"

    # Used only when architecture="routed".
    # "manual": use routing_list supplied by the user
    # "adaptive": derive routing from input-signal diagnostics
    routing_mode: str = "manual"

    # One "TCN" or "LSTM" assignment per selected view.
    # Required for routed + manual mode.
    routing_list: Optional[Tuple[str, ...]] = None

    # --------------------------------------------------
    # TRAINING
    # --------------------------------------------------

    batch_size: int = 64
    learning_rate: float = 0.0003
    weight_decay: float = 1e-5

    pre_epochs: int = 30
    con_epochs: int = 50

    feature_dim: int = 64
    high_feature_dim: int = 20
    temperature: float = 1.0

    # --------------------------------------------------
    # TEMPORAL WINDOWING
    # --------------------------------------------------

    window_size: Optional[int] = None
    stride: int = 25

    # --------------------------------------------------
    # HAR
    # --------------------------------------------------

    har_split: str = "train"
    har_view_mode: str = "groups"

    # --------------------------------------------------
    # WISDM
    # --------------------------------------------------

    wisdm_max_files_per_view: int = 5

    # --------------------------------------------------
    # PAMAP2
    # --------------------------------------------------

    hr_max_gap: float = 0.25
    recording_gap: float = 0.015

    # --------------------------------------------------
    # PATHS
    # --------------------------------------------------

    data_path: Optional[str] = None
    output_dir: str = str(
        Path(__file__).resolve().parents[1] / "p2_results"
    )
    checkpoint_dir: str = "./models"

    def __post_init__(self):
        # --------------------------------------------------
        # STRING NORMALIZATION
        # --------------------------------------------------

        string_fields = (
            "dataset",
            "condition",
            "sample_strategy",
            "architecture",
            "routing_mode",
            "har_split",
            "har_view_mode",
        )

        for field_name in string_fields:
            value = getattr(self, field_name)

            if not isinstance(value, str):
                raise TypeError(
                    f"{field_name} must be a string; "
                    f"received {type(value).__name__}."
                )

            setattr(self, field_name, value.strip().lower())

        # --------------------------------------------------
        # DATASET VALIDATION
        # --------------------------------------------------

        supported_datasets = {
            "har",
            "mhealth",
            "pamap2",
            "wisdm",
        }

        if self.dataset not in supported_datasets:
            raise ValueError(
                f"Unsupported dataset '{self.dataset}'. "
                f"Choose from {sorted(supported_datasets)}."
            )

        supported_conditions = {
            "baseline",
            "interp025",
        }

        if self.condition not in supported_conditions:
            raise ValueError(
                f"Unsupported condition '{self.condition}'. "
                f"Choose from {sorted(supported_conditions)}."
            )

        if self.condition == "interp025" and self.dataset != "pamap2":
            raise ValueError(
                "The 'interp025' condition is only supported "
                "for the PAMAP2 dataset."
            )

        # --------------------------------------------------
        # SAMPLING VALIDATION
        # --------------------------------------------------

        supported_strategies = {
            "stratified",
            "balanced",
            "random",
            "first",
        }

        if self.sample_strategy not in supported_strategies:
            raise ValueError(
                f"Unsupported sample_strategy '{self.sample_strategy}'. "
                f"Choose from {sorted(supported_strategies)}."
            )

        self._validate_integer("seed", self.seed, minimum=0)

        if self.max_samples is not None:
            self._validate_integer(
                "max_samples",
                self.max_samples,
                minimum=1,
            )

        if self.selected_view_indices is not None:
            try:
                indices = tuple(self.selected_view_indices)
            except TypeError as exc:
                raise TypeError(
                    "selected_view_indices must be a sequence of integers."
                ) from exc

            if not indices:
                raise ValueError(
                    "selected_view_indices cannot be empty."
                )

            for index in indices:
                self._validate_integer(
                    "selected_view_indices entry",
                    index,
                    minimum=0,
                )

            if len(set(indices)) != len(indices):
                raise ValueError(
                    "selected_view_indices cannot contain duplicates."
                )

            self.selected_view_indices = indices

        # --------------------------------------------------
        # ARCHITECTURE AND ROUTING VALIDATION
        # --------------------------------------------------

        supported_architectures = {
            "mlp", "tcn", "lstm",
            "temporal",
            "routed",
        }

        if self.architecture not in supported_architectures:
            raise ValueError(
                f"Unsupported architecture '{self.architecture}'. "
                f"Choose from {sorted(supported_architectures)}."
            )

        supported_routing_modes = {
            "manual",
            "adaptive",
        }

        if self.routing_mode not in supported_routing_modes:
            raise ValueError(
                f"Unsupported routing_mode '{self.routing_mode}'. "
                f"Choose from {sorted(supported_routing_modes)}."
            )

        if self.architecture != "routed":
            if self.routing_list is not None:
                raise ValueError(
                    "routing_list can only be supplied when "
                    "architecture='routed'."
                )

        elif self.architecture == "routed":
            if self.routing_mode == "manual":
                if self.routing_list is None:
                    raise ValueError(
                        "routing_list is required when using "
                        "architecture='routed' and routing_mode='manual'."
                    )

                try:
                    routing = tuple(self.routing_list)
                except TypeError as exc:
                    raise TypeError(
                        "routing_list must be a sequence containing "
                        "'TCN' or 'LSTM' values."
                    ) from exc

                if not routing:
                    raise ValueError(
                        "routing_list cannot be empty in manual routing mode."
                    )

                normalized_routing = []

                for assignment in routing:
                    if not isinstance(assignment, str):
                        raise TypeError(
                            "Every routing_list entry must be a string "
                            "('TCN' or 'LSTM')."
                        )

                    assignment = assignment.strip().upper()

                    if assignment not in {"TCN", "LSTM"}:
                        raise ValueError(
                            f"Unsupported routing assignment '{assignment}'. "
                            "Each entry must be 'TCN' or 'LSTM'."
                        )

                    normalized_routing.append(assignment)

                self.routing_list = tuple(normalized_routing)

            elif self.routing_mode == "adaptive":
                if self.routing_list is not None:
                    raise ValueError(
                        "Do not provide routing_list in adaptive mode. "
                        "The routing assignments must be derived from "
                        "the input signals."
                    )

        # --------------------------------------------------
        # TRAINING PARAMETER VALIDATION
        # --------------------------------------------------

        integer_parameters = {
            "batch_size": self.batch_size,
            "pre_epochs": self.pre_epochs,
            "con_epochs": self.con_epochs,
            "feature_dim": self.feature_dim,
            "high_feature_dim": self.high_feature_dim,
            "stride": self.stride,
            "wisdm_max_files_per_view": self.wisdm_max_files_per_view,
        }

        for name, value in integer_parameters.items():
            self._validate_integer(name, value, minimum=1)

        float_parameters = {
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "temperature": self.temperature,
            "hr_max_gap": self.hr_max_gap,
            "recording_gap": self.recording_gap,
        }

        for name, value in float_parameters.items():
            self._validate_positive_finite(name, value)

        # --------------------------------------------------
        # TEMPORAL WINDOW VALIDATION
        # --------------------------------------------------

        if self.window_size is None:
            self.window_size = (
                {"har": 128, "wisdm": 200}.get(self.dataset, 50)
            )
        else:
            self._validate_integer(
                "window_size",
                self.window_size,
                minimum=1,
            )

        self._validate_integer(
            "window_size",
            self.window_size,
            minimum=1,
        )

        # --------------------------------------------------
        # HAR VALIDATION
        # --------------------------------------------------

        if self.har_split not in {"train", "test", "all"}:
            raise ValueError(
                "har_split must be 'train', 'test', or 'all'."
            )

        if self.har_view_mode not in {"groups", "channels"}:
            raise ValueError(
                "har_view_mode must be 'groups' or 'channels'."
            )

        # --------------------------------------------------
        # PATH VALIDATION
        # --------------------------------------------------

        for name in ("output_dir", "checkpoint_dir"):
            value = getattr(self, name)

            if not isinstance(value, (str, Path)):
                raise TypeError(
                    f"{name} must be a string or pathlib.Path."
                )

            if not str(value).strip():
                raise ValueError(f"{name} cannot be empty.")

            setattr(self, name, str(value))

        if self.data_path is not None:
            if not isinstance(self.data_path, (str, Path)):
                raise TypeError(
                    "data_path must be a string, pathlib.Path, or None."
                )

            if not str(self.data_path).strip():
                raise ValueError(
                    "data_path cannot be an empty string."
                )

            self.data_path = str(self.data_path)

    # --------------------------------------------------
    # VALIDATION HELPERS
    # --------------------------------------------------

    @staticmethod
    def _validate_integer(name, value, minimum):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"{name} must be an integer; "
                f"received {type(value).__name__}."
            )

        if value < minimum:
            raise ValueError(
                f"{name} must be at least {minimum}; received {value}."
            )

    @staticmethod
    def _validate_positive_finite(name, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"{name} must be a numeric value; "
                f"received {type(value).__name__}."
            )

        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"{name} must be finite and greater than zero; "
                f"received {value}."
            )

    # --------------------------------------------------
    # PATH PROPERTIES
    # --------------------------------------------------

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.checkpoint_dir)
