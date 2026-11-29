"""Metody wzmacniania struktur liniowych (ciemnych, cienkich pęknięć).

Metody "response" zwracają mapę odpowiedzi float32 w [0, 1] (większa = bardziej
prawdopodobne pęknięcie), którą potem binaryzujemy. Metody bazowe "binary"
(Canny, Sauvola) zwracają od razu maskę binarną.
"""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np
from skimage.filters import frangi as sk_frangi
from skimage.filters import threshold_sauvola


def normalize_response(r: np.ndarray, pct: float = 99.5) -> np.ndarray:
    """Skaluje odpowiedź do [0, 1] względem percentyla (odporne na pojedyncze piki)."""
    r = r.astype(np.float32)
    r = r - r.min()
    hi = float(np.percentile(r, pct))
    if hi <= 1e-12:
        hi = float(r.max())
    if hi <= 1e-12:
        return np.zeros_like(r)
    return np.clip(r / hi, 0, 1)


# --------------------------------------------------------------- metody porównywane

def blackhat(gray: np.ndarray, ksizes=(15,)) -> np.ndarray:
    """Transformacja black-hat (zamknięcie − obraz): wydobywa ciemne struktury węższe niż element."""
    resp = np.zeros(gray.shape, np.float32)
    for k in ksizes:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k) | 1, int(k) | 1))
        resp = np.maximum(resp, cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se).astype(np.float32))
    return normalize_response(resp)


def frangi(gray: np.ndarray, sigmas=(1, 1.5, 2, 3), beta: float = 0.5, gamma: float | None = None) -> np.ndarray:
    """Wieloskalowy filtr Frangiego (wartości własne macierzy Hessego), ciemne grzbiety."""
    r = sk_frangi(gray.astype(np.float32) / 255.0, sigmas=list(sigmas), beta=beta,
                  gamma=gamma, black_ridges=True)
    return normalize_response(r)


def gabor(gray: np.ndarray, wavelengths=(4, 7, 10), n_orient: int = 8, aspect: float = 0.5) -> np.ndarray:
    """Bank parzystych filtrów Gabora; odpowiedź = maksimum po orientacjach i skalach.

    Obraz jest odwracany (pęknięcie jasne), a jądra mają zerową średnią, więc jednorodne
    tło daje odpowiedź ~0.
    """
    inv = 1.0 - gray.astype(np.float32) / 255.0
    resp = np.zeros(gray.shape, np.float32)
    for lam in wavelengths:
        sigma = 0.56 * lam
        ks = int(6 * sigma) | 1
        for i in range(n_orient):
            theta = np.pi * i / n_orient
            kern = cv2.getGaborKernel((ks, ks), sigma, theta, lam, aspect, 0, ktype=cv2.CV_32F)
            kern -= kern.mean()
            kern /= np.abs(kern).sum() + 1e-12
            resp = np.maximum(resp, cv2.filter2D(inv, cv2.CV_32F, kern))
    return normalize_response(np.clip(resp, 0, None))


# --------------------------------------------------------------- metody bazowe

def canny(gray: np.ndarray, high_pct: float = 98.0, low_ratio: float = 0.4, close_ksize: int = 3) -> np.ndarray:
    """Detektor Canny'ego; progi z percentyla modułu gradientu. Podwójne krawędzie
    pęknięcia są scalane zamknięciem morfologicznym."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    high = float(np.percentile(mag, high_pct))
    edges = cv2.Canny(gray, low_ratio * high, high, L2gradient=True)
    if close_ksize > 1:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, se)
    return edges > 0


def sauvola(gray: np.ndarray, window: int = 25, k: float = 0.2) -> np.ndarray:
    """Progowanie lokalne Sauvoli: piksel = pęknięcie, gdy jest ciemniejszy od lokalnego progu."""
    t = threshold_sauvola(gray, window_size=int(window) | 1, k=k)
    return gray < t


# nazwa -> (funkcja, rodzaj wyjścia)
METHODS: dict[str, tuple[Callable[..., np.ndarray], str]] = {
    "blackhat": (blackhat, "response"),
    "frangi": (frangi, "response"),
    "gabor": (gabor, "response"),
    "canny": (canny, "binary"),
    "sauvola": (sauvola, "binary"),
}
