"""Przetwarzanie wstępne: skala szarości, korekcja oświetlenia, CLAHE, filtr medianowy."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PreprocConfig:
    illumination: str | None = "gaussian"  # "gaussian" | "morph" | None
    illum_sigma: float = 25.0              # skala tła (px); znacznie większa niż szerokość pęknięcia
    clahe: bool = True
    clahe_clip: float = 2.0
    clahe_tile: int = 8
    median_ksize: int = 3                  # 0/1 = wyłączony


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def correct_illumination(gray: np.ndarray, method: str = "gaussian", sigma: float = 25.0) -> np.ndarray:
    """Usuwa nierównomierne oświetlenie przez podzielenie obrazu przez oszacowane tło.

    - ``gaussian``: tło = silne rozmycie Gaussa,
    - ``morph``: tło = zamknięcie morfologiczne dużym elementem (usuwa ciemne, cienkie
      struktury, więc pęknięcia nie "przeciekają" do tła).
    """
    g = gray.astype(np.float32)
    if method == "gaussian":
        bg = cv2.GaussianBlur(g, (0, 0), sigma)
    elif method == "morph":
        k = int(2 * sigma) | 1
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, se)
        bg = cv2.GaussianBlur(bg, (0, 0), sigma / 2)
    else:
        raise ValueError(f"Nieznana metoda korekcji oświetlenia: {method}")
    out = g / np.maximum(bg, 1.0) * float(bg.mean())
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_clahe(gray: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def preprocess(img: np.ndarray, cfg: PreprocConfig | None = None) -> np.ndarray:
    """Pełny łańcuch przetwarzania wstępnego -> obraz uint8 w skali szarości."""
    cfg = cfg or PreprocConfig()
    g = to_gray(img)
    if cfg.illumination:
        g = correct_illumination(g, cfg.illumination, cfg.illum_sigma)
    if cfg.clahe:
        g = apply_clahe(g, cfg.clahe_clip, cfg.clahe_tile)
    if cfg.median_ksize and cfg.median_ksize > 1:
        g = cv2.medianBlur(g, int(cfg.median_ksize) | 1)
    return g
