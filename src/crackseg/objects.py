"""Klasyfikacja wykrytych obiektów: pęknięcie czy tekstura?

Na asfalcie ok. 2/3 fałszywych pikseli to całe fałszywe obiekty (skupiska ciemnych ziaren
kruszywa), które przechodzą przez filtr długości i wydłużenia. Dlatego po segmentacji
opisujemy każdy obiekt cechami i odrzucamy te, które nie wyglądają jak pęknięcie.

Dwa warianty:
- **reguła** – progi na wybranych cechach (np. średnia odpowiedź filtra wzdłuż szkieletu),
  dobierane na zbiorze walidacyjnym;
- **las losowy** (random forest) na wszystkich cechach, uczony na zbiorze treningowym –
  podejście w duchu CrackIT (Oliveira & Correia, 2013) i CrackForest (Shi i in., 2016);
  to uczenie maszynowe, ale nie sieć neuronowa.

Model i reguła są związane z metodą bazową, na której je dobrano (cechy zależą od mapy
odpowiedzi danej metody).
"""

from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

FEATURES = [
    "length",          # długość szkieletu [px]
    "resp_mean",       # średnia odpowiedź filtra na szkielecie
    "resp_p25",        # 25. percentyl odpowiedzi na szkielecie (czy cały obiekt jest "silny")
    "contrast",        # jasność otoczenia − jasność obiektu (obraz po przetw. wstępnym)
    "width_mean",      # pole / długość ≈ średnia szerokość
    "branch_density",  # punkty rozgałęzień na piksel szkieletu (tekstura = "krzaczaste")
    "straightness",    # oś główna elipsy / długość szkieletu (1 = prosty)
    "solidity",        # pole / pole otoczki wypukłej
]

_N8 = np.ones((3, 3), np.uint8)


def object_features(mask: np.ndarray, gray: np.ndarray, response: np.ndarray | None):
    """Zwraca (etykiety, DataFrame cech z indeksem = etykieta obiektu)."""
    labels, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return labels, pd.DataFrame(columns=FEATURES)
    sk = skeletonize(mask)
    nb = cv2.filter2D(sk.astype(np.uint8), -1, _N8, borderType=cv2.BORDER_CONSTANT) - sk.astype(np.uint8)
    branch = sk & (nb >= 3)
    resp = response if response is not None else 1.0 - gray.astype(np.float32) / 255.0
    g = gray.astype(np.float32)
    rows = {}
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        pad = 5
        sl = (slice(max(sl[0].start - pad, 0), sl[0].stop + pad), slice(max(sl[1].start - pad, 0), sl[1].stop + pad))
        o = labels[sl] == i
        sko = sk[sl] & o
        L = int(sko.sum())
        area = int(o.sum())
        r = resp[sl][sko] if L else resp[sl][o]
        ring = cv2.dilate(o.astype(np.uint8), _N8, iterations=4).astype(bool) & ~mask[sl]
        ys, xs = np.nonzero(o)
        if area >= 3:
            cov = np.cov(np.stack([xs, ys]).astype(float))
            major = 4 * np.sqrt(max(np.linalg.eigvalsh(cov)[-1], 0))
        else:
            major = 0.0
        hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
        hull_area = max(cv2.contourArea(hull), 1.0)
        rows[i] = {
            "length": L,
            "resp_mean": float(r.mean()),
            "resp_p25": float(np.percentile(r, 25)),
            "contrast": float(g[sl][ring].mean() - g[sl][o].mean()) if ring.any() else 0.0,
            "width_mean": area / max(L, 1),
            "branch_density": float(branch[sl][o].sum()) / max(L, 1),
            "straightness": major / max(L, 1),
            "solidity": min(area / hull_area, 1.0),
        }
    return labels, pd.DataFrame.from_dict(rows, orient="index")[FEATURES]


def object_labels(labels: np.ndarray, gt: np.ndarray, tol: float = 2.0, min_frac: float = 0.5) -> pd.Series:
    """Etykieta obiektu = pęknięcie, jeśli ≥ ``min_frac`` jego pikseli leży ≤ ``tol`` px od referencji."""
    near = ndi.distance_transform_edt(~gt) <= tol if gt.any() else np.zeros_like(gt)
    n = labels.max()
    tot = np.bincount(labels.ravel(), minlength=n + 1)
    hit = np.bincount(labels[near], minlength=n + 1)
    idx = np.arange(1, n + 1)
    return pd.Series(hit[idx] / np.maximum(tot[idx], 1) >= min_frac, index=idx)


def keep_objects(labels: np.ndarray, keep_ids) -> np.ndarray:
    keep = np.zeros(labels.max() + 1, bool)
    keep[np.asarray(list(keep_ids), dtype=int)] = True
    keep[0] = False
    return keep[labels]


def apply_rule(feats: pd.DataFrame, rule: dict) -> pd.Index:
    """Reguła: słownik ``{cecha: próg}`` – obiekt zostaje, gdy każda cecha ≥ próg.
    Próg ujemny w kluczu z przedrostkiem ``max_`` oznacza górne ograniczenie, np. ``{"max_branch_density": 0.4}``."""
    ok = pd.Series(True, index=feats.index)
    for k, t in rule.items():
        if k.startswith("max_"):
            ok &= feats[k[4:]] <= t
        else:
            ok &= feats[k] >= t
    return feats.index[ok]


class ObjectClassifier:
    """Las losowy na cechach obiektów (scikit-learn)."""

    def __init__(self, n_estimators: int = 300, min_samples_leaf: int = 3, seed: int = 0):
        from sklearn.ensemble import RandomForestClassifier

        self.model = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                                            class_weight="balanced", random_state=seed, n_jobs=-1)
        self.threshold = 0.5

    def fit(self, X: pd.DataFrame, y) -> "ObjectClassifier":
        self.model.fit(X[FEATURES].values, np.asarray(y, bool))
        return self

    def proba(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0)
        return self.model.predict_proba(X[FEATURES].values)[:, 1]

    def importances(self) -> pd.Series:
        return pd.Series(self.model.feature_importances_, index=FEATURES).sort_values(ascending=False)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "ObjectClassifier":
        with open(path, "rb") as f:
            return pickle.load(f)


@lru_cache(maxsize=8)
def _cached_model(path: str) -> ObjectClassifier:
    return ObjectClassifier.load(path)


def filter_objects_by_class(mask, gray, response, mode: str, rule: dict | None = None,
                            model_path: str | None = None, threshold: float | None = None) -> np.ndarray:
    """Etap potoku: odrzuca obiekty sklasyfikowane jako tekstura (``mode`` = "rule" | "rf")."""
    if not mask.any():
        return mask
    labels, feats = object_features(mask, gray, response)
    if mode == "rule":
        keep = apply_rule(feats, rule or {})
    elif mode == "rf":
        if not model_path:
            raise ValueError("Dla object_filter='rf' podaj object_model (ścieżka do modelu)")
        clf = _cached_model(str(model_path))
        t = clf.threshold if threshold is None else threshold
        keep = feats.index[clf.proba(feats) >= t]
    else:
        raise ValueError(f"Nieznany tryb klasyfikacji obiektów: {mode}")
    return keep_objects(labels, keep)


def collect_objects(samples, cfg, max_side: int | None = None, tol: float = 2.0) -> pd.DataFrame:
    """Uruchamia potok (bez klasyfikacji obiektów) i zbiera cechy + etykiety obiektów.

    Zwraca DataFrame: image, obj, cechy, is_crack, n_pix, tp_pix (piksele ≤ tol od referencji).
    """
    from dataclasses import replace

    from .io import imread, resize_max_side
    from .pipeline import run_pipeline

    base = replace(cfg, object_filter=None)
    out = []
    for s in samples:
        img0 = imread(s.image)
        img, _ = resize_max_side(img0, max_side)
        gt, _ = resize_max_side(s.load_gt(img0.shape[:2]), max_side, is_mask=True)
        r = run_pipeline(img, base)
        labels, feats = object_features(r.mask, r.gray, r.response)
        if feats.empty:
            continue
        near = ndi.distance_transform_edt(~gt) <= tol if gt.any() else np.zeros_like(gt)
        n = labels.max()
        feats["is_crack"] = object_labels(labels, gt, tol)
        feats["n_pix"] = np.bincount(labels.ravel(), minlength=n + 1)[feats.index]
        feats["tp_pix"] = np.bincount(labels[near], minlength=n + 1)[feats.index]
        feats.insert(0, "obj", feats.index)
        feats.insert(0, "image", s.name)
        out.append(feats.reset_index(drop=True))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
