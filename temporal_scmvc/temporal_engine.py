import csv
from time import perf_counter
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from network_temporal import NetworkTemporal
from network_temporal_routed import NetworkTemporalRouted
from loss2 import ContrastiveLoss
from metric import valid
from temporal_data import load_temporal_data


# ============================================================
# REPRODUCIBILITY
# ============================================================

def setup_seed(seed):
    """Set random seeds for reproducible experiments."""

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    np.random.seed(seed)
    random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """Use CUDA when available; otherwise use CPU."""

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


# ============================================================
# EXPERIMENT NAMING
# ============================================================

def _safe_tag(value):
    """
    Convert a configuration value into a filename-safe string.
    """

    value = str(value).strip()
    value = value.replace(".", "p")
    value = value.replace("-", "m")
    value = re.sub(r"[^A-Za-z0-9_]+", "", value)

    return value or "none"

def _experiment_tag(config):
    """
    Build a configuration-specific experiment tag.

    The same tag is used for evaluation histories and checkpoints
    to prevent different experiment configurations from
    overwriting one another.
    """

    # --------------------------------------------------
    # ARCHITECTURE AND ROUTING
    # --------------------------------------------------

    architecture_tag = config.architecture

    if config.architecture == "routed":

        if config.routing_list is None:
            routing_tag = "no-routing"
        else:
            routing_tag = "-".join(config.routing_list)

        architecture_tag = (
            f"routed_{config.routing_mode}_{routing_tag}"
        )

    # --------------------------------------------------
    # SAMPLING
    # --------------------------------------------------

    sample_strategy = config.sample_strategy

    selected_views = config.selected_view_indices

    if selected_views is None:
        selected_views_tag = "allviews"
    else:
        selected_views_tag = (
            "views-" + "-".join(str(v) for v in selected_views)
        )

    # --------------------------------------------------
    # DATASET-SPECIFIC PREPROCESSING
    # --------------------------------------------------

    dataset_specific_parts = []

    if config.dataset == "har":
        dataset_specific_parts.extend([
            f"split-{config.har_split}",
            f"viewmode-{config.har_view_mode}",
        ])

    elif config.dataset == "wisdm":
        dataset_specific_parts.append(
            f"maxfiles-{config.wisdm_max_files_per_view}"
        )

    elif (
        config.dataset == "pamap2"
        and config.condition == "interp025"
    ):
        dataset_specific_parts.extend([
            f"hrmaxgap-{_safe_tag(config.hr_max_gap)}",
            f"recordinggap-{_safe_tag(config.recording_gap)}",
        ])

    # --------------------------------------------------
    # COMMON EXPERIMENT CONFIGURATION
    # --------------------------------------------------

    tag_parts = [
        architecture_tag,
        config.dataset,
        config.condition,
        f"n{config.max_samples}",
        f"sampling-{sample_strategy}",
        selected_views_tag,
        *dataset_specific_parts,
        f"w{config.window_size}",
        f"s{config.stride}",
        f"b{config.batch_size}",
        f"fd{config.feature_dim}",
        f"hfd{config.high_feature_dim}",
        f"lr{_safe_tag(config.learning_rate)}",
        f"wd{_safe_tag(config.weight_decay)}",
        f"temp{_safe_tag(config.temperature)}",
        f"pre{config.pre_epochs}",
        f"con{config.con_epochs}",
        f"seed{config.seed}",
    ]

    return "_".join(
        _safe_tag(part)
        for part in tag_parts
    )

# ============================================================
# SCMVC VIEW WEIGHTING
# Original PAMAP2 controlled implementation
# ============================================================

def compute_view_value(rs, H, view):
    """
    Calculate normalized view weights using the original
    SCMVC self-weighting formulation.

    The caller should execute this function under torch.no_grad().
    """

    N = H.shape[0]

    if N == 0:
        raise ValueError(
            "Cannot calculate view weights for an empty batch."
        )

    weights = []

    H = F.normalize(H, dim=1)

    global_sim = torch.matmul(H, H.t())

    global_sim = torch.nan_to_num(
        global_sim,
        nan=0.0,
        posinf=1e4,
        neginf=-1e4,
    )

    for v in range(view):

        r = F.normalize(rs[v], dim=1)

        view_sim = torch.matmul(r, r.t())
        related_sim = torch.matmul(r, H.t())

        view_sim = torch.nan_to_num(
            view_sim,
            nan=0.0,
            posinf=1e4,
            neginf=-1e4,
        )

        related_sim = torch.nan_to_num(
            related_sim,
            nan=0.0,
            posinf=1e4,
            neginf=-1e4,
        )

        w_v = (
            torch.sum(view_sim)
            + torch.sum(global_sim)
            - 2 * torch.sum(related_sim)
        ) / (N * N)

        w_v = torch.clamp(w_v, -10.0, 10.0)

        weights.append(torch.exp(-w_v))

    weights = torch.stack(weights)

    weights = weights / (
        torch.sum(weights) + 1e-8
    )

    return weights.view(-1)


# ============================================================
# TRAINING UTILITIES
# ============================================================

def _optimizer_step(model, optimizer, loss, max_grad_norm=5.0):
    """
    Perform a safe optimization step.

    Returns:
        True  - optimizer step completed
        False - non-finite loss or gradient detected
    """

    if not torch.isfinite(loss).all():
        optimizer.zero_grad(set_to_none=True)
        return False

    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=max_grad_norm,
    )

    if not torch.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        return False

    optimizer.step()

    return True


# ============================================================
# PRETRAINING
# Reconstruction objective
# ============================================================

def pretrain(
    model,
    data_loader,
    optimizer,
    view,
    device,
    epoch,
):
    model.train()

    mse = torch.nn.MSELoss()

    total_loss = 0.0
    successful_batches = 0
    skipped_batches = 0

    for xs, _, _ in data_loader:

        xs = [x.to(device) for x in xs]

        optimizer.zero_grad(set_to_none=True)

        xrs, _, _, _ = model(xs)

        loss = sum(
            mse(xs[v], xrs[v])
            for v in range(view)
        )

        step_successful = _optimizer_step(
            model,
            optimizer,
            loss,
        )

        if not step_successful:
            skipped_batches += 1
            continue

        total_loss += loss.detach().item()
        successful_batches += 1

    if successful_batches == 0:
        raise RuntimeError(
            f"Pretraining epoch {epoch}: "
            "no batches completed a valid optimizer step."
        )

    avg_loss = total_loss / successful_batches

    print(
        f"[Pretrain] Epoch {epoch} "
        f"Loss: {avg_loss:.6f} "
        f"| Successful batches: {successful_batches} "
        f"| Skipped batches: {skipped_batches}"
    )

    return {
        "loss": avg_loss,
        "successful_batches": successful_batches,
        "skipped_batches": skipped_batches,
    }


# ============================================================
# CONTRASTIVE TRAINING
# Reconstruction + weighted contrastive objective
# ============================================================

def contrastive_train(
    model,
    data_loader,
    optimizer,
    contrastive_loss_fn,
    view,
    device,
    epoch,
):
    model.train()

    mse = torch.nn.MSELoss()

    total_loss = 0.0
    successful_batches = 0
    skipped_batches = 0

    for xs, _, _ in data_loader:

        xs = [x.to(device) for x in xs]

        optimizer.zero_grad(set_to_none=True)

        xrs, zs, rs, H = model(xs)

        # Calculate view weights without gradients.
        with torch.no_grad():

            weights = compute_view_value(
                rs,
                H,
                view,
            )

        # Reconstruction objective.
        loss = sum(
            mse(xs[v], xrs[v])
            for v in range(view)
        )

        # Weighted contrastive objective.
        # ContrastiveLoss already applies weights internally.
        for v in range(view):

            loss = loss + contrastive_loss_fn(
                H,
                rs[v],
                weights[v],
            )

        step_successful = _optimizer_step(
            model,
            optimizer,
            loss,
        )

        if not step_successful:
            skipped_batches += 1
            continue

        total_loss += loss.detach().item()
        successful_batches += 1

    if successful_batches == 0:
        raise RuntimeError(
            f"Contrastive epoch {epoch}: "
            "no batches completed a valid optimizer step."
        )

    avg_loss = total_loss / successful_batches

    print(
        f"[Train] Epoch {epoch} "
        f"Loss: {avg_loss:.6f} "
        f"| Successful batches: {successful_batches} "
        f"| Skipped batches: {skipped_batches}"
    )

    return {
        "loss": avg_loss,
        "successful_batches": successful_batches,
        "skipped_batches": skipped_batches,
    }


# ============================================================
# EVALUATION
# Clustering metrics are evaluation-only
# ============================================================

def evaluate_model(
    model,
    device,
    dataset,
    view,
    data_size,
    class_num,
    epoch,
    seed,
    eval_batch_size=None,
):
    """
    Evaluate fused representation H.

    ACC, NMI, ARI and PUR are reported only.
    They do not influence training or checkpoint selection.
    """

    acc, nmi, ari, pur = valid(
        model,
        device,
        dataset,
        view,
        data_size,
        class_num,
        eval_h=True,
        epoch=epoch,
        kmeans_seed=seed,
        kmeans_n_init=10,
        return_ari=True,
        eval_batch_size=eval_batch_size,
    )

    return {
        "epoch": epoch,
        "acc": float(acc),
        "nmi": float(nmi),
        "ari": float(ari),
        "pur": float(pur),
    }


# ============================================================
# EXPERIMENT RESULT SAVING
# ============================================================

def save_evaluation_history(config, history):
    """Save epoch-level evaluation results to a CSV file."""

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{_experiment_tag(config)}.csv"

    output_path = output_dir / filename

    fieldnames = [
        "epoch",
        "acc",
        "nmi",
        "ari",
        "pur",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(history)

    print("\nEvaluation history saved:")
    print(output_path)

    return output_path


# ============================================================
# MAIN EXPERIMENT ENGINE
# ============================================================

def run_temporal_experiment(config):
    """
    Run a complete Temporal SCMVC experiment.

    Supports controlled encoders, the temporal CNN and manual routing.

    Dataset loading is dispatched through temporal_data.py.
    The original SCMVC training and evaluation procedures
    are shared across supported architectures.
    """

    # --------------------------------------------------------
    # Reproducibility and device
    # --------------------------------------------------------

    setup_seed(config.seed)

    device = get_device()

    print("\n===== TEMPORAL SCMVC EXPERIMENT =====")
    print("Dataset:", config.dataset)
    print("Condition:", config.condition)
    print("Architecture:", config.architecture)
    print("Seed:", config.seed)
    print("Using device:", device)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print("\n===== LOADING DATA =====")

    dataset, dims, view, data_size, class_num = (
        load_temporal_data(config)
    )

    print("Dataset size:", data_size)
    print("View dimensions:", dims)
    print("Number of views:", view)
    print("Number of classes:", class_num)
    print("Window size:", config.window_size)
    if config.dataset == "har":
        print("Stride determined by the supplied HAR windows")
    else:
        print("Stride:", config.window_size if config.dataset == "wisdm" else config.stride)

    # --------------------------------------------------------
    # Data validation
    # --------------------------------------------------------

    if view <= 0:
        raise ValueError(
            f"Invalid number of views: {view}"
        )

    if len(dims) != view:
        raise ValueError(
            f"Number of input dimensions ({len(dims)}) "
            f"does not match number of views ({view})."
        )

    if data_size <= 0:
        raise ValueError(
            f"Dataset contains no samples: {data_size}"
        )

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    controlled = config.architecture in {"mlp", "tcn", "lstm"}
    # Encoder initialization and dropout consume different numbers of draws.
    generator = torch.Generator().manual_seed(config.seed) if controlled else None
    data_loader = torch.utils.data.DataLoader(
        dataset,
        generator=generator,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
    )

    print("\n===== DATA CONFIGURATION =====")
    print("Batch size:", config.batch_size)
    print("Number of batches:", len(data_loader))

    if len(data_loader) == 0:
        raise ValueError(
            "DataLoader contains zero batches. "
            "Check dataset size and batch_size because "
            "drop_last=True."
        )

    # --------------------------------------------------------
    # Model selection
    # --------------------------------------------------------

    if controlled:
        from network_controlled import ControlledSCMVC

        steps = {v.shape[1] for v in dataset.views}
        if steps != {config.window_size}:
            raise ValueError(f"Loaded window lengths {steps} disagree with {config.window_size}")
        model = ControlledSCMVC(
            config.architecture, config.window_size, dims,
            config.feature_dim, config.high_feature_dim,
        ).to(device)
    elif config.architecture == "temporal":

        print("Architecture: Temporal CNN")

        model = NetworkTemporal(
            view=view,
            input_size=dims,
            feature_dim=config.feature_dim,
            high_feature_dim=config.high_feature_dim,
            device=device,
            seq_len=config.window_size,
        ).to(device)

    elif config.architecture == "routed":

        if config.routing_mode != "manual":
            raise NotImplementedError(
                "Adaptive routing has not been implemented yet. "
                "Currently, only manual routing is supported."
            )

        if config.routing_list is None:
            raise ValueError(
                "Manual routed architecture requires routing_list."
            )

        if len(config.routing_list) != view:
            raise ValueError(
                f"Routing list contains "
                f"{len(config.routing_list)} assignments, "
                f"but the dataset has {view} views."
            )

        print("Architecture: Routed Temporal Network")
        print("Routing mode:", config.routing_mode)
        print("Routing assignments:", config.routing_list)

        model = NetworkTemporalRouted(
            view=view,
            input_size=dims,
            feature_dim=config.feature_dim,
            high_feature_dim=config.high_feature_dim,
            device=device,
            seq_len=config.window_size,
            routing_list=config.routing_list,
        ).to(device)

    else:
        raise ValueError(
            f"Unsupported architecture: {config.architecture}"
        )

    # --------------------------------------------------------
    # Optimizer and contrastive loss
    # --------------------------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    contrastive_loss_fn = ContrastiveLoss(
        config.batch_size,
        config.temperature,
        device,
    ).to(device)

    # --------------------------------------------------------
    # Pretraining phase
    # --------------------------------------------------------

    print("\n===== PRETRAINING =====")

    phase_start = perf_counter()
    pretraining_history = []

    for epoch in range(1, config.pre_epochs + 1):

        epoch_result = pretrain(
            model,
            data_loader,
            optimizer,
            view,
            device,
            epoch,
        )

        pretraining_history.append(epoch_result)

    pre_seconds = perf_counter() - phase_start

    # Preserve the original learning-rate reduction.
    for group in optimizer.param_groups:
        group["lr"] *= 0.3

    print(
        "\nLearning rate after reduction:",
        optimizer.param_groups[0]["lr"],
    )

    # --------------------------------------------------------
    # Contrastive training phase
    # --------------------------------------------------------

    print("\n===== CONTRASTIVE TRAINING =====")

    phase_start = perf_counter()
    evaluation_history = []
    contrastive_history = []

    for epoch in range(1, config.con_epochs + 1):

        train_result = contrastive_train(
            model,
            data_loader,
            optimizer,
            contrastive_loss_fn,
            view,
            device,
            epoch,
        )

        contrastive_history.append(train_result)

        # Evaluation only.
        # No metric-based checkpoint selection or early stopping.
        evaluation_result = evaluate_model(
            model,
            device,
            dataset,
            view,
            data_size,
            class_num,
            epoch,
            config.seed,
            eval_batch_size=64 if controlled else None,
        )

        evaluation_history.append(evaluation_result)

    joint_seconds = perf_counter() - phase_start
    if not evaluation_history:
        raise RuntimeError(
            "No evaluation results were produced. "
            "Check that con_epochs is greater than zero."
        )

    # --------------------------------------------------------
    # Save final-epoch checkpoint
    # --------------------------------------------------------

    checkpoint_dir = Path(config.checkpoint_path)
    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_filename = (
        f"{_experiment_tag(config)}_final.pth"
    )

    checkpoint_path = checkpoint_dir / checkpoint_filename

    torch.save(
        model.state_dict(),
        checkpoint_path,
    )

    print("\nFinal-epoch checkpoint saved:")
    print(checkpoint_path)

    # --------------------------------------------------------
    # Save evaluation history
    # --------------------------------------------------------

    results_path = save_evaluation_history(
        config,
        evaluation_history,
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    final_results = evaluation_history[-1]

    print("\n===== FINAL RESULTS =====")
    print("Dataset:", config.dataset)
    print("Condition:", config.condition)
    print("Architecture:", config.architecture)
    print("Seed:", config.seed)
    print("ACC:", f"{final_results['acc']:.4f}")
    print("NMI:", f"{final_results['nmi']:.4f}")
    print("ARI:", f"{final_results['ari']:.4f}")
    print("PUR:", f"{final_results['pur']:.4f}")

    return {
        "config": config,
        "pre_seconds": pre_seconds,
        "joint_seconds": joint_seconds,
        "pretraining_history": pretraining_history,
        "contrastive_history": contrastive_history,
        "evaluation_history": evaluation_history,
        "final_results": final_results,
        "checkpoint_path": checkpoint_path,
        "results_path": results_path,
    }
