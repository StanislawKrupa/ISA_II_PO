"""Kontrola jakości danych: wykrywanie masek obróconych/odbitych względem zdjęć.

W CRACK500 (wersja z Kaggle) część masek jest obrócona o 180° lub 90° względem zdjęć
– najpewniej zdjęcia z telefonu miały znacznik orientacji EXIF, który zgubiono przy
ponownym zapisie plików, a maski wykonano na obrazie obróconym zgodnie z EXIF.

Metoda: pęknięcie jest ciemną, cienką strukturą, więc średnia odpowiedź filtra black-hat
pod poprawnie ułożoną maską jest wyraźnie wyższa niż średnia w całym obrazie. Sprawdzamy
8 przekształceń (obroty i odbicia) i wybieramy to o najwyższym wyniku. Przekształcenie
z dyskretnego zbioru 8 możliwości – nie dopasowujemy maski do detektora, tylko
wybieramy jedną z orientacji, przy ogromnej różnicy wyników (patrz ``margin``).
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .io import MASK_TRANSFORMS, Sample, imread, load_mask
from .methods import blackhat
from .preprocessing import preprocess

_CANDIDATES = ["id", "rot180", "fliplr", "flipud", "rot90", "rot270", "transpose", "antitranspose"]


def orientation_scores(image: np.ndarray, raw_mask: np.ndarray, work_side: int = 480) -> dict[str, float]:
    """Wynik dla każdego przekształcenia maski: średnia odpowiedź pod maską / średnia globalna."""
    h, w = image.shape[:2]
    f = work_side / max(h, w)
    small = cv2.resize(image, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    resp = blackhat(preprocess(small), ksizes=(21,))
    base = float(resp.mean()) + 1e-9
    scores = {}
    for name in _CANDIDATES:
        m = MASK_TRANSFORMS[name](raw_mask)
        if abs(m.shape[0] / m.shape[1] - h / w) > 0.01 * h / w or not m.any():
            continue
        ms = cv2.resize(m.astype(np.float32), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA) > 0.3
        if ms.any():
            scores[name] = float(resp[ms].mean()) / base
    return scores


def check_mask_orientation(samples: list[Sample], min_score: float = 1.2, min_margin: float = 1.25) -> pd.DataFrame:
    """Raport orientacji masek. Kolumna ``suggested`` to proponowana wartość ``mask_transform``;
    ``needs_review`` = wynik niejednoznaczny (do obejrzenia ręcznie)."""
    rows = []
    for s in samples:
        if s.mask is None:
            continue
        img = imread(s.image)
        raw = load_mask(s.mask)  # bez korekty i bez skalowania
        sc = orientation_scores(img, raw)
        if not sc:
            rows.append({"image": s.name, "suggested": "", "score_id": np.nan, "score_best": np.nan,
                         "margin": np.nan, "needs_review": True})
            continue
        best = max(sc, key=sc.get)
        second = max([v for k, v in sc.items() if k != best], default=np.nan)
        rows.append({
            "image": s.name,
            "suggested": "" if best == "id" else best,
            "score_id": sc.get("id", np.nan),
            "score_best": sc[best],
            "margin": sc[best] / second if second == second else np.inf,
            "needs_review": bool(sc[best] < min_score or (sc[best] / second if second == second else np.inf) < min_margin),
        })
    return pd.DataFrame(rows)
