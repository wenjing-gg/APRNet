import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree


def surface_distances(a, b, spacing_mm):
    present_a, present_b = np.any(a), np.any(b)
    if not (present_a and present_b):
        distance = float(np.linalg.norm(np.multiply(a.shape, spacing_mm))) if present_a or present_b else 0.0
        return distance, distance

    def surface(mask):
        return np.argwhere(mask & ~binary_erosion(mask)) * spacing_mm

    left, right = surface(a), surface(b)
    distances = np.concatenate((cKDTree(left).query(right)[0], cKDTree(right).query(left)[0]))
    return float(np.percentile(distances, 95)), float(distances.mean())


def overlap(pred, truth):
    n_pred, n_true = np.count_nonzero(pred), np.count_nonzero(truth)
    if not n_pred or not n_true:
        score = float(n_pred == n_true)
        return dict.fromkeys(("dice", "ppv", "recall", "iou"), score)
    tp = np.count_nonzero(pred & truth)
    return {
        "dice": 2 * tp / (n_pred + n_true),
        "ppv": tp / n_pred,
        "recall": tp / n_true,
        "iou": tp / (n_pred + n_true - tp),
    }


def case_metrics(pred, truth, spacing_mm, *, score_bscr=True):
    if pred.shape != truth.shape:
        raise ValueError(f"Prediction and label shapes differ: {pred.shape}, {truth.shape}")
    if not np.isin(truth, [0, 1, 2]).all():
        raise ValueError("Expected labels 0 (background), 1 (left), 2 (right)")
    scores = {"dice_fg": overlap(pred > 0, truth > 0)["dice"]}
    if score_bscr:
        swapped = ((pred == 1) & (truth == 2)) | ((pred == 2) & (truth == 1))
        scores["bscr"] = np.count_nonzero(swapped) / max(1, np.count_nonzero(truth))

    for label, side in ((1, "left"), (2, "right")):
        a, b = pred == label, truth == label
        scores.update({f"{key}_{side}": val for key, val in overlap(a, b).items()})
        scores[f"hd95_{side}"], scores[f"assd_{side}"] = surface_distances(a, b, spacing_mm)
    for key in ("dice", "hd95", "assd"):
        scores[f"{key}_mean"] = (scores[f"{key}_left"] + scores[f"{key}_right"]) / 2
    return scores
