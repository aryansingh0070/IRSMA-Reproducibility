"""Evaluation metrics: Image AUROC, Pixel AUROC, Pixel F1-max, and AU-PRO (FPR<=0.3)."""

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score


def compute_image_auroc(scores: list[float], labels: list[int]) -> float:
    if len(set(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def compute_pixel_auroc(maps: np.ndarray, masks: np.ndarray) -> float:
    flat_m = masks.reshape(-1)
    if len(np.unique(flat_m)) < 2:
        return float("nan")
    return float(roc_auc_score(flat_m, maps.reshape(-1)))


def compute_pixel_f1_max(maps: np.ndarray, masks: np.ndarray, num_thresholds: int = 100) -> float:
    flat_s = maps.reshape(-1)
    flat_m = masks.reshape(-1).astype(bool)
    if flat_m.sum() == 0:
        return float("nan")
    lo, hi = float(flat_s.min()), float(flat_s.max())
    if hi <= lo:
        return 0.0
    thresholds = np.linspace(lo, hi, num_thresholds)
    best_f1 = 0.0
    for th in thresholds:
        pred = flat_s >= th
        tp = np.logical_and(pred, flat_m).sum()
        fp = np.logical_and(pred, ~flat_m).sum()
        fn = np.logical_and(~pred, flat_m).sum()
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1 = float(2 * tp / denom)
            if f1 > best_f1:
                best_f1 = f1
    return best_f1


def compute_au_pro(maps: np.ndarray, masks: np.ndarray, max_fpr: float = 0.3, num_thresholds: int = 100) -> float:
    """Compute Area Under Per-Region Overlap curve up to max_fpr."""
    anom_idx = np.where(masks.sum(axis=(1, 2)) > 0)[0]
    if len(anom_idx) == 0:
        return float("nan")

    # Precompute connected components for anomalous masks
    regions = []
    for idx in anom_idx:
        comp, n_comp = label(masks[idx] > 0)
        for c_id in range(1, n_comp + 1):
            regions.append((idx, comp == c_id))
    if not regions:
        return float("nan")

    neg_mask = masks == 0
    total_neg = int(neg_mask.sum())
    if total_neg == 0:
        return float("nan")

    lo, hi = float(maps.min()), float(maps.max())
    if hi <= lo:
        return 0.0
    thresholds = np.linspace(hi, lo, num_thresholds)

    fprs, pros = [], []
    for th in thresholds:
        pred = maps >= th
        fpr = float(np.logical_and(pred, neg_mask).sum() / total_neg)
        if fpr > max_fpr:
            continue
        overlaps = [float(pred[idx][reg].mean()) for idx, reg in regions]
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)))

    if len(fprs) < 2:
        return 0.0
    order = np.argsort(fprs)
    fprs_s = np.array(fprs)[order]
    pros_s = np.array(pros)[order]
    area = float(np.trapezoid(pros_s, fprs_s))
    return area / max_fpr
