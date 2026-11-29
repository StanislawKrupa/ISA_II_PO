"""Binaryzacja i post-processing masek: Otsu / histereza, filtracja obiektów, łączenie przerw."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.filters import apply_hysteresis_threshold, threshold_otsu
from skimage.measure import label
from skimage.morphology import skeletonize

_N8 = np.ones((3, 3), dtype=np.uint8)


def binarize(response: np.ndarray, method: str = "hysteresis", high: float | None = None,
             low_ratio: float = 0.7, high_pct: float | None = 98.0) -> np.ndarray:
    """Binaryzuje mapę odpowiedzi.

    ``high`` – próg górny (w jednostkach znormalizowanej odpowiedzi). Domyślnie
    ``max(Otsu, percentyl high_pct)``: sam Otsu na odpowiedziach o długim ogonie
    (black-hat, Gabor) daje zbyt niski próg, a pęknięcia zajmują zwykle < 2–5% obrazu.
    Dla histerezy próg dolny = ``low_ratio * high`` (rozrost od pewnych "ziaren").
    """
    if response.max() <= 0:
        return np.zeros(response.shape, bool)
    if high is not None:
        t = float(high)
    else:
        t = float(threshold_otsu(response))
        if high_pct:
            t = max(t, float(np.percentile(response, high_pct)))
    if method == "otsu" or method == "fixed":
        return response > t
    if method == "hysteresis":
        return apply_hysteresis_threshold(response, low_ratio * t, t)
    raise ValueError(f"Nieznana metoda binaryzacji: {method}")


def endpoints(skel: np.ndarray) -> np.ndarray:
    """Końce szkieletu (piksele z co najwyżej jednym sąsiadem w sąsiedztwie 8)."""
    nb = cv2.filter2D(skel.astype(np.uint8), -1, _N8, borderType=cv2.BORDER_CONSTANT) - skel.astype(np.uint8)
    return skel & (nb <= 1)


def bridge_gaps(mask: np.ndarray, max_gap: float = 5.0) -> np.ndarray:
    """Łączy przerwy: każdy koniec szkieletu jest łączony odcinkiem z najbliższym pikselem
    szkieletu *innego* obiektu, jeśli leży on w odległości ≤ ``max_gap``."""
    if max_gap <= 0 or not mask.any():
        return mask
    skel = skeletonize(mask)
    lab = label(mask, connectivity=2)
    pts = np.argwhere(skel)
    ends = np.argwhere(endpoints(skel))
    if len(pts) < 2 or len(ends) == 0:
        return mask
    tree = cKDTree(pts)
    pt_lab = lab[pts[:, 0], pts[:, 1]]
    out = mask.astype(np.uint8)
    for e, cand in zip(ends, tree.query_ball_point(ends, max_gap)):
        le = lab[e[0], e[1]]
        cand = [c for c in cand if pt_lab[c] != le]
        if not cand:
            continue
        d = np.linalg.norm(pts[cand] - e, axis=1)
        p = pts[cand[int(np.argmin(d))]]
        cv2.line(out, (int(e[1]), int(e[0])), (int(p[1]), int(p[0])), 1, thickness=1)
    return out.astype(bool)


def filter_objects(mask: np.ndarray, min_area: int = 30, min_elongation: float = 5.0,
                   min_length: float = 25.0) -> np.ndarray:
    """Usuwa obiekty małe i niewydłużone.

    Wydłużenie = (długość szkieletu)² / pole ≈ długość / szerokość. Dla pęknięcia 60×3 px
    wynosi ~20, dla okrągłej plamy ~0–1. Miara działa też dla pęknięć zakrzywionych
    i rozgałęzionych (w odróżnieniu od stosunku osi elipsy). Dodatkowo usuwane są
    obiekty o szkielecie krótszym niż ``min_length`` px (fragmenty tekstury).
    """
    if not mask.any():
        return mask
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    area = np.bincount(lab.ravel(), minlength=n + 1).astype(float)
    skel = skeletonize(mask)
    slen = np.bincount(lab[skel], minlength=n + 1).astype(float)
    elong = np.divide(slen ** 2, area, out=np.zeros_like(area), where=area > 0)
    keep = (area >= min_area) & (elong >= min_elongation) & (slen >= min_length)
    keep[0] = False
    return keep[lab]


def postprocess(mask: np.ndarray, min_area: int = 30, min_elongation: float = 5.0,
                max_gap: float = 5.0, min_length: float = 25.0) -> np.ndarray:
    """Łączenie przerw, a następnie usuwanie małych, krótkich i niewydłużonych obiektów."""
    mask = bridge_gaps(mask, max_gap)
    return filter_objects(mask, min_area, min_elongation, min_length)
