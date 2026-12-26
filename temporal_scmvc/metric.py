
import numpy as np
import torch
from sklearn.cluster import KMeans
import torch.nn.functional as F
from sklearn import metrics
from scipy.optimize import linear_sum_assignment


def safe_normalize(x):
    """Robust row-wise L2 normalization with multiple safety layers"""

    # Layer 1: Convert to float64 for better precision
    if x.dtype == np.float32:
        x = x.astype(np.float64)

    # Layer 2: Handle NaN/Inf
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)

    # Layer 3: Clip extreme values
    x = np.clip(x, -10.0, 10.0)

    # Layer 4: Compute norm with epsilon
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)

    # Layer 5: Normalize
    result = x / norms

    # Layer 6: Final clip
    result = np.clip(result, -10.0, 10.0)

    # Layer 7: Back to float32 if needed
    if result.dtype == np.float64:
        result = result.astype(np.float32)

    return result


def clustering_metrics(y_true, y_pred):
    """Clustering metrics with error handling"""

    acc = clustering_accuracy(y_true, y_pred)
    nmi = metrics.normalized_mutual_info_score(y_true, y_pred)
    ari = metrics.adjusted_rand_score(y_true, y_pred)
    pur = purity_score(y_true, y_pred)

    return acc, nmi, ari, pur


def clustering_accuracy(y_true, y_pred):
    """Hungarian algorithm with support for arbitrary label IDs"""

    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)

    if y_true.size == 0 or y_pred.size == 0:
        raise ValueError("y_true and y_pred must not be empty.")

    if y_true.size != y_pred.size:
        raise ValueError("y_true and y_pred must have the same length.")

    # Remap arbitrary label IDs to contiguous indices.
    _, y_true = np.unique(y_true, return_inverse=True)
    _, y_pred = np.unique(y_pred, return_inverse=True)

    D = max(y_pred.max(), y_true.max()) + 1

    w = np.zeros((D, D), dtype=np.int64)

    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1

    ind = linear_sum_assignment(w.max() - w)

    return sum(w[i, j] for i, j in zip(ind[0], ind[1])) / y_pred.size


def purity_score(y_true, y_pred):
    """Purity with safe division"""

    contingency_matrix = metrics.cluster.contingency_matrix(y_true, y_pred)

    if contingency_matrix.sum() == 0:
        return 0.0

    return np.sum(np.amax(contingency_matrix, axis=0)) / np.sum(contingency_matrix)


# ========================
# IMPROVED VALIDATION
# ========================
def valid(
    model,
    device,
    dataset,
    view,
    data_size,
    class_num,
    eval_h=True,
    epoch=0,
    kmeans_seed=42,
    kmeans_n_init=10,
    return_ari=False,
    eval_batch_size=None,
):

    model.eval()

    Xs = [[] for _ in range(view)]
    Ys = []

    # Collect dataset
    for xs, y, _ in dataset:
        for v in range(view):
            x_v = (
                xs[v].cpu().numpy()
                if torch.is_tensor(xs[v])
                else np.asarray(xs[v])
            )
            Xs[v].append(x_v)

        Ys.append(int(y.item()) if torch.is_tensor(y) else int(y))

    Xs = [np.array(x, dtype=np.float32) for x in Xs]
    Y = np.array(Ys, dtype=np.int64)

    # Bound activation memory while preserving dataset order for a single fit.
    batch = len(Y) if eval_batch_size is None else eval_batch_size
    if batch < 1 or len(Y) != data_size or not len(Y):
        raise ValueError(f"Epoch {epoch}: invalid evaluation batch or sample count")
    chunks = []
    with torch.no_grad():
        for start in range(0, len(Y), batch):
            inputs = [torch.tensor(x[start:start + batch], dtype=torch.float32, device=device)
                      for x in Xs]
            _, _, rs, H = model(inputs)
            selected = [H] if eval_h else rs
            parts = [torch.clamp(F.normalize(x, dim=1, eps=1e-8), -5.0, 5.0)
                     for x in selected]
            result = parts[0] if eval_h else torch.cat(parts, dim=1)
            chunks.append(result.detach().cpu().numpy())
    features = np.concatenate(chunks, axis=0)

    if len(features) != data_size or len(Y) != data_size:
        raise ValueError(f"Epoch {epoch}: evaluation sample count mismatch")
    if not np.isfinite(features).all():
        raise ValueError(f"Epoch {epoch}: non-finite evaluation features")

    features = safe_normalize(features)
    if np.all(features == features[0]):
        raise ValueError(f"Epoch {epoch}: all evaluation embeddings are identical")
    if np.std(features) < 1e-6:
        raise ValueError(f"Epoch {epoch}: negligible feature variation")

    kmeans = KMeans(
        n_clusters=class_num,
        init="k-means++",
        n_init=kmeans_n_init,
        max_iter=300,
        tol=1e-4,
        algorithm="lloyd",
        random_state=kmeans_seed,
    )
    y_pred = kmeans.fit_predict(features)
    acc, nmi, ari, pur = clustering_metrics(Y, y_pred)
    if not np.isfinite([acc, nmi, ari, pur]).all():
        raise ValueError(f"Epoch {epoch}: non-finite clustering score")

    print(
        f"Epoch {epoch:3d} | ACC: {acc:.4f} | "
        f"NMI: {nmi:.4f} | ARI: {ari:.4f} | PUR: {pur:.4f}"
    )
    return (acc, nmi, ari, pur) if return_ari else (acc, nmi, pur)
