
from dataloader_har_temporal import load_har_temporal
from dataloader_mhealth_temporal import load_mhealth_temporal
from dataloader_pamap_temporal import (
    load_pamap2_temporal,
    load_pamap2_temporal_interpolated,
)
from dataloader_wisdm_temporal import load_wisdm_temporal


def load_temporal_data(config):
    """
    Unified data-loading interface for Temporal SCMVC.

    Parameters
    ----------
    config : ExperimentConfig
        Experiment configuration from temporal_configs.py.

    Returns
    -------
    dataset, dims, view, data_size, class_num
        Common output contract used by all existing loaders.
    """

    dataset_name = config.dataset.lower()

    # Centralized sampling-index output directory.
    indices_dir = config.output_path / "indices"

    selected_views = (
        list(config.selected_view_indices)
        if config.selected_view_indices is not None
        else None
    )

    # --------------------------------------------------
    # HAR
    # --------------------------------------------------
    if dataset_name == "har":

        result = load_har_temporal(
            data_path=config.data_path,
            split=config.har_split,
            view_mode=config.har_view_mode,
            selected_view_indices=selected_views,
            max_samples=config.max_samples,
            seed=config.seed,
            sample_strategy=config.sample_strategy,
            indices_dir=indices_dir,
        )

    # --------------------------------------------------
    # MHEALTH
    # --------------------------------------------------
    elif dataset_name == "mhealth":

        result = load_mhealth_temporal(
            data_path=config.data_path,
            max_samples=config.max_samples,
            window_size=config.window_size,
            stride=config.stride,
            selected_view_indices=selected_views,
            seed=config.seed,
            sample_strategy=config.sample_strategy,
            indices_dir=indices_dir,
        )

    # --------------------------------------------------
    # PAMAP2
    # --------------------------------------------------
    elif dataset_name == "pamap2":

        common_args = {
            "data_path": config.data_path,
            "max_samples": config.max_samples,
            "window_size": config.window_size,
            "stride": config.stride,
            "selected_view_indices": selected_views,
            "seed": config.seed,
            "sample_strategy": config.sample_strategy,
            "indices_dir": indices_dir,
        }

        if config.condition == "interp025":

            result = load_pamap2_temporal_interpolated(
                **common_args,
                hr_max_gap=config.hr_max_gap,
                recording_gap=config.recording_gap,
            )

        else:

            result = load_pamap2_temporal(**common_args)

    # --------------------------------------------------
    # WISDM
    # --------------------------------------------------
    elif dataset_name == "wisdm":

        result = load_wisdm_temporal(
            data_root=config.data_path,
            window_size=config.window_size,
            max_files_per_view=config.wisdm_max_files_per_view,
            selected_view_indices=selected_views,
            max_samples=config.max_samples,
            seed=config.seed,
            sample_strategy=config.sample_strategy,
            indices_dir=indices_dir,
        )

    else:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}"
        )

    # --------------------------------------------------
    # VALIDATE COMMON LOADER OUTPUT
    # --------------------------------------------------
    if not isinstance(result, tuple) or len(result) != 5:
        raise RuntimeError(
            f"{dataset_name} loader must return exactly "
            "(dataset, dims, view, data_size, class_num)"
        )

    dataset, dims, view, data_size, class_num = result

    if len(dims) != view:
        raise RuntimeError(
            f"{dataset_name}: number of dimensions ({len(dims)}) "
            f"does not match number of views ({view})"
        )

    if any(dim <= 0 for dim in dims):
        raise RuntimeError(
            f"{dataset_name}: all view dimensions must be positive; "
            f"received {dims}"
        )

    if len(dataset) != data_size:
        raise RuntimeError(
            f"{dataset_name}: dataset length ({len(dataset)}) "
            f"does not match data_size ({data_size})"
        )

    if view <= 0 or data_size <= 0 or class_num <= 0:
        raise RuntimeError(
            f"{dataset_name}: invalid loader output "
            f"(view={view}, data_size={data_size}, "
            f"class_num={class_num})"
        )

    print("\n===== UNIFIED DATA LOADER SUMMARY =====")
    print(f"Dataset:       {dataset_name}")
    print(f"Condition:     {config.condition}")
    print(f"Samples:       {data_size}")
    print(f"Views:         {view}")
    print(f"View dims:     {dims}")
    print(f"Classes:       {class_num}")
    print(f"Indices dir:   {indices_dir}")
    print("=======================================\n")

    return dataset, dims, view, data_size, class_num
