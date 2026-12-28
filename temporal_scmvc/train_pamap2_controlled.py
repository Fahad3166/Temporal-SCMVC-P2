
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import numpy as np
import random
import argparse
import torch.nn.functional as F

from network_temporal import NetworkTemporal

from dataloader_pamap_temporal import (
    load_pamap2_temporal,
    load_pamap2_temporal_interpolated,
)

from loss2 import ContrastiveLoss
from metric import valid


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Controlled Temporal SCMVC experiment on PAMAP2"
)

parser.add_argument(
    "--condition",
    type=str,
    choices=["baseline", "interp025"],
    required=True,
    help="baseline or interp025",
)

parser.add_argument('--batch_size', default=64, type=int)
parser.add_argument('--learning_rate', default=0.0003, type=float)
parser.add_argument('--weight_decay', default=1e-5, type=float)

parser.add_argument('--pre_epochs', default=20, type=int)
parser.add_argument('--con_epochs', default=20, type=int)

parser.add_argument('--feature_dim', default=64, type=int)
parser.add_argument('--high_feature_dim', default=20, type=int)

parser.add_argument('--temperature', default=1.0, type=float)

parser.add_argument('--window_size', default=50, type=int)
parser.add_argument('--stride', default=25, type=int)

parser.add_argument('--max_samples', default=1000, type=int)
parser.add_argument('--seed', default=42, type=int)

parser.add_argument('--hr_max_gap', default=0.25, type=float)

parser.add_argument(
    "--check_only",
    action="store_true",
    help="Load and validate the dataset without training",
)

args = parser.parse_args()


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)
print("Experiment condition:", args.condition)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def setup_seed(seed):

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    np.random.seed(seed)
    random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


setup_seed(args.seed)


# ============================================================
# LOAD DATA
# ============================================================

print("\n===== LOADING PAMAP2 DATA =====")

if args.condition == "baseline":

    print("Preprocessing: Original zero-filled HR")

    dataset, dims, view, data_size, class_num = (
        load_pamap2_temporal(
            window_size=args.window_size,
            stride=args.stride,
            max_samples=args.max_samples,
            seed=args.seed,
            sample_strategy="stratified",
        )
    )

    checkpoint_path = (
       f"./models/pamap_temporal_baseline"
       f"_n{args.max_samples}"
       f"_pre{args.pre_epochs}"
       f"_con{args.con_epochs}"
       f"_seed{args.seed}_final.pth"
    )


elif args.condition == "interp025":

    print("Preprocessing: HR interpolation")
    print("Maximum interpolation gap:", args.hr_max_gap)

    dataset, dims, view, data_size, class_num = (
        load_pamap2_temporal_interpolated(
            window_size=args.window_size,
            stride=args.stride,
            max_samples=args.max_samples,
            seed=args.seed,
            sample_strategy="stratified",
            hr_max_gap=args.hr_max_gap,
        )
    )

    checkpoint_path = (
       f"./models/pamap_temporal_interp025"
       f"_n{args.max_samples}"
       f"_pre{args.pre_epochs}"
       f"_con{args.con_epochs}"
       f"_seed{args.seed}_final.pth"
    )


# ============================================================
# DATA LOADER
# ============================================================

data_loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=args.batch_size,
    shuffle=True,
    drop_last=True,
)

print("\n===== DATA CONFIGURATION =====")

print("dims =", dims)
print("view =", view)
print("data_size =", data_size)
print("class_num =", class_num)
print("batch_size =", args.batch_size)
print("number of batches =", len(data_loader))

if args.check_only:

    print("\n===== LOADING CHECK PASSED =====")
    print("Condition:", args.condition)
    print("Dataset size:", len(dataset))
    print("View dimensions:", dims)
    print("Number of views:", view)
    print("Number of classes:", class_num)

    for i in range(view):
        print(
            f"View {i + 1} shape:",
            dataset[0][0][i].shape
        )

    raise SystemExit(0)


# ============================================================
# VIEW WEIGHT FUNCTION
# Original implementation preserved
# ============================================================

def compute_view_value(rs, H, view):

    N = H.shape[0]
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
# PRETRAINING
# Original implementation preserved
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

    for xs, _, _ in data_loader:

        xs = [x.to(device) for x in xs]

        optimizer.zero_grad()

        xrs, _, _, _ = model(xs)

        loss = sum(
            mse(xs[v], xrs[v])
            for v in range(view)
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(data_loader)

    print(
        f"[Pretrain] Epoch {epoch} "
        f"Loss: {avg_loss:.6f}"
    )

    return avg_loss


# ============================================================
# CONTRASTIVE TRAINING
# Original implementation preserved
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

    for xs, _, _ in data_loader:

        xs = [x.to(device) for x in xs]

        optimizer.zero_grad()

        xrs, zs, rs, H = model(xs)

        with torch.no_grad():

            w = compute_view_value(
                rs,
                H,
                view,
            )

        loss = 0.0

        for v in range(view):

            loss = loss + mse(
                xs[v],
                xrs[v],
            )

        for v in range(view):

            loss = loss + contrastive_loss_fn(
                H,
                rs[v],
                w[v],
            )

        if torch.isnan(loss):

            print(
                f"Warning: NaN loss at epoch {epoch}, "
                "skipping batch"
            )

            continue

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(data_loader)

    print(
        f"[Train] Epoch {epoch} "
        f"Loss: {avg_loss:.6f}"
    )

    return avg_loss


# ============================================================
# MODEL
# ============================================================

os.makedirs("./models", exist_ok=True)

model = NetworkTemporal(
    view=view,
    input_size=dims,
    feature_dim=args.feature_dim,
    high_feature_dim=args.high_feature_dim,
    device=device,
    seq_len=args.window_size,
).to(device)


# ============================================================
# OPTIMIZER AND LOSS
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=args.learning_rate,
    weight_decay=args.weight_decay,
)

contrastive_loss_fn = ContrastiveLoss(
    args.batch_size,
    args.temperature,
    device,
).to(device)


# ============================================================
# PRETRAINING PHASE
# ============================================================

print("\n===== PRETRAINING =====")

for epoch in range(1, args.pre_epochs + 1):

    pretrain(
        model,
        data_loader,
        optimizer,
        view,
        device,
        epoch,
    )


# Original learning-rate reduction
for g in optimizer.param_groups:

    g["lr"] *= 0.3


print(
    "\nLearning rate after reduction:",
    optimizer.param_groups[0]["lr"],
)


# ============================================================
# CONTRASTIVE TRAINING PHASE
# Fixed epochs; no metric-based selection or stopping
# ============================================================

print("\n===== CONTRASTIVE TRAINING =====")

evaluation_history = []

for epoch in range(1, args.con_epochs + 1):

    contrastive_train(
        model,
        data_loader,
        optimizer,
        contrastive_loss_fn,
        view,
        device,
        epoch,
    )

    # Evaluation only.
    # ACC, NMI and PUR do not influence training,
    # checkpoint selection or stopping.

    acc, nmi, pur = valid(
        model,
        device,
        dataset,
        view,
        data_size,
        class_num,
        eval_h=True,
        epoch=epoch,
        kmeans_seed=args.seed,
        kmeans_n_init=10,
    )

    evaluation_history.append(
        {
            "epoch": epoch,
            "acc": acc,
            "nmi": nmi,
            "pur": pur,
        }
    )


# ============================================================
# SAVE FINAL EPOCH CHECKPOINT
# ============================================================

torch.save(
    model.state_dict(),
    checkpoint_path,
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n===== FINAL EXPERIMENT RESULTS =====")

print("Condition:", args.condition)
print("Seed:", args.seed)
print("Pretraining epochs:", args.pre_epochs)
print("Contrastive epochs:", args.con_epochs)

print("Checkpoint saved:", checkpoint_path)

if evaluation_history:

    final = evaluation_history[-1]

    print("\nFinal epoch:", final["epoch"])

    print(
        f"Final ACC: {final['acc']:.4f}"
    )

    print(
        f"Final NMI: {final['nmi']:.4f}"
    )

    print(
        f"Final PUR: {final['pur']:.4f}"
    )

print("\nTraining completed.")
