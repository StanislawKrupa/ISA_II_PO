"""Metryki segmentacji z tolerancją położenia (domyślnie 2 px).

Precision: odsetek pikseli predykcji leżących ≤ tol od pęknięcia referencyjnego.
Recall: odsetek pikseli referencji leżących ≤ tol od predykcji.
IoU: wersja ścisła (piksel w piksel) oraz z tolerancją:
    TP = (TP_pred + TP_gt) / 2,  IoU_tol = TP / (TP + FP + FN).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def segmentation_metrics(pred: np.ndarray, gt: np.ndarray, tol: float = 2.0) -> dict:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    n_pred, n_gt = int(pred.sum()), int(gt.sum())

    if n_gt == 0 or n_pred == 0:
        tp_p = tp_g = 0
    else:
        d_to_gt = ndi.distance_transform_edt(~gt)
        d_to_pred = ndi.distance_transform_edt(~pred)
        tp_p = int((pred & (d_to_gt <= tol)).sum())
        tp_g = int((gt & (d_to_pred <= tol)).sum())

    out = {"n_pred": n_pred, "n_gt": n_gt, "tp_pred": tp_p, "tp_gt": tp_g,
           "fp_ratio": n_pred / pred.size}
    out.update(prf_from_counts(n_pred, n_gt, tp_p, tp_g))
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    out["iou"] = inter / union if union else 1.0
    return out


def prf_from_counts(n_pred, n_gt, tp_p, tp_g) -> dict:
    """P/R/F1/IoU_tol z liczników (działa też dla sum po zbiorze = metryki "micro").

    Obraz bez pęknięć i bez predykcji: wszystkie metryki = 1. Obraz bez pęknięć
    z predykcją: P = F1 = IoU = 0, R nieokreślone (NaN).
    """
    if n_gt == 0 and n_pred == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "iou_tol": 1.0}
    p = tp_p / n_pred if n_pred else 0.0
    r = tp_g / n_gt if n_gt else float("nan")
    f1 = 2 * p * r / (p + r) if n_gt and (p + r) > 0 else 0.0
    tp = (tp_p + tp_g) / 2
    fp, fn = n_pred - tp_p, n_gt - tp_g
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1, "iou_tol": iou}


def error_map(pred: np.ndarray, gt: np.ndarray, tol: float = 2.0) -> np.ndarray:
    """Mapa błędów BGR: zielony = TP, czerwony = FP, niebieski = FN (z tolerancją)."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    h, w = pred.shape
    out = np.zeros((h, w, 3), np.uint8)
    d_gt = ndi.distance_transform_edt(~gt) if gt.any() else np.full(pred.shape, np.inf)
    d_pr = ndi.distance_transform_edt(~pred) if pred.any() else np.full(pred.shape, np.inf)
    out[pred & (d_gt <= tol)] = (0, 200, 0)
    out[pred & (d_gt > tol)] = (0, 0, 230)
    out[gt & (d_pr > tol)] = (230, 120, 0)
    return out
