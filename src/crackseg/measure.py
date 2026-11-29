"""Pomiar pęknięć: długość ze szkieletu, szerokość z transformaty odległości."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

SQRT2 = float(np.sqrt(2.0))


def mm_per_px_from_reference(ref_length_px: float, ref_length_mm: float) -> float:
    """Skala z obiektu referencyjnego w kadrze (np. linijka, moneta 1 zł = 23 mm)."""
    if ref_length_px <= 0:
        raise ValueError("Długość obiektu referencyjnego w px musi być > 0")
    return ref_length_mm / ref_length_px


def skeleton_length_per_label(skel: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    """Długość szkieletu każdego obiektu: krok poziomy/pionowy = 1, ukośny = √2.

    Krok ukośny liczony jest tylko wtedy, gdy nie da się go "obejść" dwoma krokami
    ortogonalnymi (unikamy podwójnego liczenia w narożnikach szkieletu 8-spójnego).
    """
    s = skel.astype(bool)
    L = np.zeros(n + 1)
    right = s[:, :-1] & s[:, 1:]
    down = s[:-1, :] & s[1:, :]
    dr = s[:-1, :-1] & s[1:, 1:] & ~s[:-1, 1:] & ~s[1:, :-1]
    dl = s[:-1, 1:] & s[1:, :-1] & ~s[:-1, :-1] & ~s[1:, 1:]
    for pairs, lab, w in (
        (right, labels[:, :-1], 1.0),
        (down, labels[:-1, :], 1.0),
        (dr, labels[:-1, :-1], SQRT2),
        (dl, labels[:-1, 1:], SQRT2),
    ):
        L += w * np.bincount(lab[pairs], minlength=n + 1)
    return L


def measure_cracks(mask: np.ndarray, mm_per_px: float | None = None, min_length_px: float = 0.0):
    """Mierzy każde pęknięcie (składową 8-spójną maski).

    Zwraca (DataFrame z wierszem na pęknięcie, słownik podsumowania, szkielet).
    Szerokość lokalna w punkcie szkieletu = 2·d − 1, gdzie d to odległość do tła
    (dla linii 1 px daje 1, dla 3 px daje 3).
    """
    mask = mask.astype(bool)
    skel = skeletonize(mask) if mask.any() else np.zeros_like(mask)
    labels, n = ndi.label(mask, structure=np.ones((3, 3)))
    dt = ndi.distance_transform_edt(mask)
    width_map = np.where(skel, 2 * dt - 1, 0)

    length = skeleton_length_per_label(skel, labels, n)
    area = np.bincount(labels.ravel(), minlength=n + 1)
    sk_lab = labels[skel]
    sk_cnt = np.bincount(sk_lab, minlength=n + 1)
    w_sum = np.bincount(sk_lab, weights=width_map[skel], minlength=n + 1)
    w_max = np.zeros(n + 1)
    np.maximum.at(w_max, sk_lab, width_map[skel])
    objs = ndi.find_objects(labels)

    rows = []
    for i in range(1, n + 1):
        if length[i] < min_length_px or sk_cnt[i] == 0:
            continue
        sl = objs[i - 1]
        cy, cx = ndi.center_of_mass(labels[sl] == i)
        row = {
            "id": i,
            "length_px": length[i],
            "mean_width_px": w_sum[i] / sk_cnt[i],
            "max_width_px": w_max[i],
            "area_px": int(area[i]),
            "cx": cx + sl[1].start,
            "cy": cy + sl[0].start,
        }
        if mm_per_px:
            row["length_mm"] = row["length_px"] * mm_per_px
            row["mean_width_mm"] = row["mean_width_px"] * mm_per_px
            row["max_width_mm"] = row["max_width_px"] * mm_per_px
        rows.append(row)
    df = pd.DataFrame(rows)

    summary = {"n_cracks": len(df), "total_length_px": float(df["length_px"].sum()) if len(df) else 0.0}
    if len(df):
        # średnia szerokość ważona długością (dłuższe pęknięcia mają większy wpływ)
        summary["mean_width_px"] = float(np.average(df["mean_width_px"], weights=df["length_px"] + 1e-9))
        summary["max_width_px"] = float(df["max_width_px"].max())
    else:
        summary["mean_width_px"] = summary["max_width_px"] = 0.0
    if mm_per_px:
        for k in ("total_length", "mean_width", "max_width"):
            summary[f"{k}_mm"] = summary[f"{k}_px"] * mm_per_px
    return df, summary, skel
