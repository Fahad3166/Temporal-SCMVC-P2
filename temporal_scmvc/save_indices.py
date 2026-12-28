import hashlib
import json
from pathlib import Path

import numpy as np
import os
import tempfile

# ============================================================
# PREPROCESSING CONFIGURATION IDENTIFIER
# ============================================================

def _index_config_id(config):
    """
    Generate a deterministic identifier for a preprocessing
    configuration without creating excessively long filenames.
    """

    serialized = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()[:16]


# ============================================================
# SAVE WINDOW INDICES
# ============================================================

def save_window_indices(
    dataset,
    seed,
    window_starts,
    subject_ids,
    sampled_indices,
    labels,
    window_length,
    stride,
    extra=None,
    save_dir="p2_results/indices",
    max_samples=None,
    sample_strategy=None,
    selected_view_indices=None,
):
    """
    Save sampling indices and reproducibility metadata.

    The filename identifies the preprocessing configuration
    independently of model architecture and training settings.
    """

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # PREPROCESSING CONFIGURATION
    # --------------------------------------------------

    index_config = {
        "dataset": str(dataset),
        "seed": int(seed),
        "max_samples": (
            int(max_samples)
            if max_samples is not None
            else None
        ),
        "sample_strategy": sample_strategy,
        "selected_view_indices": (
            [int(v) for v in selected_view_indices]
            if selected_view_indices is not None
            else None
        ),
        "window_length": int(window_length),
        "stride": int(stride),
        "extra": extra if extra is not None else {},
    }

    config_id = _index_config_id(index_config)

    # --------------------------------------------------
    # CONFIGURATION-SPECIFIC FILENAME
    # --------------------------------------------------

    sample_tag = (
        f"n{max_samples}"
        if max_samples is not None
        else "nAll"
    )

    filename = (
        f"{dataset}_{sample_tag}_"
        f"seed{seed}_cfg{config_id}_indices.npz"
    )

    path = save_dir / filename

    # --------------------------------------------------
    # INDEX PAYLOAD
    # --------------------------------------------------

    payload = {
        "window_starts": np.asarray(
            window_starts, dtype=np.int64
        ),
        "subject_ids": np.asarray(subject_ids),
        "sampled_indices": np.asarray(
            sampled_indices, dtype=np.int64
        ),
        "labels": np.asarray(labels, dtype=np.int64),
        "window_length": int(window_length),
        "stride": int(stride),
        "config_id": config_id,
        "index_config_json": json.dumps(
            index_config, sort_keys=True
        ),
    }

    if extra:
        payload["extra"] = np.array([extra], dtype=object)

# --------------------------------------------------
#  SAFE SAVE AND REPRODUCIBILITY CHECK
# --------------------------------------------------

    with tempfile.NamedTemporaryFile(
        dir=save_dir,
        suffix=".npz",
        delete=False,
    ) as tmp:

        temp_path = Path(tmp.name)

    try:
        np.savez_compressed(temp_path, **payload)

        try:
            # Create the destination only if it does not exist.
            os.link(temp_path, path)

        except FileExistsError:

            comparison_keys = (
                "window_starts",
                "subject_ids",
                "sampled_indices",
                "labels",
                "window_length",
                "stride",
                "config_id",
                "index_config_json",
            )

            with np.load(path, allow_pickle=False) as existing:

                for key in comparison_keys:

                    if key not in existing.files:
                        raise ValueError(
                            f"Missing field '{key}' in existing "
                            f"index file: {path}"
                        )

                    if not np.array_equal(
                        existing[key],
                        payload[key],
                    ):
                        raise ValueError(
                            f"Reproducibility conflict for "
                            f"'{key}' in {path}. "
                            "Existing file preserved."
                        )

            print(f"[save_window_indices] reused {path}")

        else:
            print(f"[save_window_indices] wrote {path}")

    finally:
        temp_path.unlink(missing_ok=True)

    return str(path)