
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import numpy as np
import random
import argparse
import torch.nn.functional as F

from network_temporal import NetworkTemporal
from dataloader_pamap_temporal import (
    load_pamap2_temporal_interpolated,
)
from loss2 import ContrastiveLoss
from metric import valid


# ========================
# CONFIG
# ========================
parser = argparse.ArgumentParser(
    description="Temporal SCMVC on PAMAP2 with HR interpolation"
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

args = parser.parse_args()

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ========================
# SEED
# ========================
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


setup_seed(args.seed)


# ========================
# LOAD INTERPOLATED DATA
# ========================
print("\n===== LOADING INTERPOLATED PAMAP2 DATA =====")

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

data_loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=args.batch_size,
    shuffle=True,
    drop_last=True,
)

print("dims =", dims)
print("view =", view)
print("data_size =", data_size)
print("class_num =", class_num)


# ========================
# SAFE VIEW WEIGHT FUNCTION
# ========================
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
    weights = weights / (torch.sum(weights) + 1e-8)

    return weights.view(-1)


# ========================
# TRAIN FUNCTIONS
# ========================
def pretrain(model, data_loader, optimizer, view, device, epoch):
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
        f"[Pretrain] Epoch {epoch} Loss: {avg_loss:.6f}"
    )

    return avg_loss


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
            w = compute_view_value(rs, H, view)

        loss = 0.0

        for v in range(view):
            loss = loss + mse(xs[v], xrs[v])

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
        f"[Train] Epoch {epoch} Loss: {avg_loss:.6f}"
    )

    return avg_loss


# ========================
# MAIN
# ========================
os.makedirs("./models", exist_ok=True)

model = NetworkTemporal(
    view=view,
    input_size=dims,
    feature_dim=args.feature_dim,
    high_feature_dim=args.high_feature_dim,
    device=device,
    seq_len=args.window_size,
).to(device)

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


# ========================
# PRETRAINING
# ========================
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


# Same learning-rate reduction as baseline.
for g in optimizer.param_groups:
    g["lr"] *= 0.3


# ========================
# CONTRASTIVE TRAINING
# ========================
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
    # Metrics are not used for checkpoint selection.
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

    print(
        f"[Eval] Epoch {epoch} "
        f"ACC: {acc:.4f} "
        f"NMI: {nmi:.4f} "
        f"PUR: {pur:.4f}"
    )


# ========================
# SAVE FINAL CHECKPOINT
# ========================
checkpoint_path = (
    "./models/pamap_temporal_interp025_final.pth"
)

torch.save(
    model.state_dict(),
    checkpoint_path,
)

print("\n===== FINAL RESULTS =====")

print("Training epochs:", args.con_epochs)
print("Checkpoint:", checkpoint_path)

print("\nFinal epoch metrics:")

if evaluation_history:
    final = evaluation_history[-1]

    print("Final Epoch:", final["epoch"])
    print(f"Final ACC: {final['acc']:.4f}")
    print(f"Final NMI: {final['nmi']:.4f}")
    print(f"Final PUR: {final['pur']:.4f}")

print("\nTraining completed.")
