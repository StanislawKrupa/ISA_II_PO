"""Wczytywanie/zapis obrazów i masek oraz obsługa zbiorów testowych (pliki CSV).

Uwaga: cv2.imread/imwrite nie obsługują na Windows ścieżek z polskimi znakami,
dlatego używamy np.fromfile + cv2.imdecode (i odwrotnie przy zapisie).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_EXT = IMG_EXT | {".mat"}
# typowe przyrostki nazw masek w zbiorach CFD / CRACK500 / DeepCrack
_MASK_SUFFIX = re.compile(r"(_mask|_gt|_label|_lab|_seg)$", re.IGNORECASE)


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise IOError(f"Nie można wczytać obrazu: {path}")
    return img


def imwrite(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if img.dtype == bool:
        img = img.astype(np.uint8) * 255
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError(f"Nie można zapisać obrazu: {path}")
    buf.tofile(str(path))


# korekty orientacji maski względem zdjęcia (kolumna ``mask_transform`` w CSV)
MASK_TRANSFORMS = {
    "": lambda m: m,
    "id": lambda m: m,
    "rot90": lambda m: np.rot90(m, 1),     # 90° przeciwnie do ruchu wskazówek zegara
    "rot180": lambda m: np.rot90(m, 2),
    "rot270": lambda m: np.rot90(m, 3),
    "fliplr": np.fliplr,
    "flipud": np.flipud,
    "transpose": lambda m: m.T,
    "antitranspose": lambda m: np.rot90(m, 2).T,
}


def load_mask(path: str | Path | None, shape: tuple[int, int] | None = None,
              transform: str | None = None) -> np.ndarray:
    """Wczytuje maskę referencyjną jako tablicę bool (True = pęknięcie).

    ``transform`` – korekta orientacji (patrz ``MASK_TRANSFORMS``); w CRACK500 część masek
    jest obrócona względem zdjęć. Maska o innych proporcjach niż obraz NIE jest
    rozciągana – zgłaszany jest błąd (wcześniej taka maska była po cichu zniekształcana).

    - ``None`` / pusta ścieżka -> maska pusta (obraz bez pęknięć, np. Kaggle "Negative");
    - ``.mat`` (CrackForest): pole ``groundTruth.Segmentation`` (1 = tło, 2 = pęknięcie);
    - obrazy: próg 127; jeśli >50% pikseli to "pęknięcie", maska jest odwracana
      (niektóre wersje zbiorów mają czarne pęknięcia na białym tle).
    """
    if path is None or (isinstance(path, float) and np.isnan(path)) or str(path).strip() == "":
        if shape is None:
            raise ValueError("Dla pustej maski trzeba podać shape")
        return np.zeros(shape, dtype=bool)

    path = Path(path)
    if path.suffix.lower() == ".mat":
        mat = loadmat(str(path))
        seg = np.asarray(mat["groundTruth"][0, 0]["Segmentation"])
        mask = seg == seg.max() if seg.max() > 1 else seg > 0
    else:
        m = imread(path, cv2.IMREAD_GRAYSCALE)
        mask = m > 127
        if mask.mean() > 0.5:
            mask = ~mask
    mask = np.ascontiguousarray(MASK_TRANSFORMS[transform or ""](mask))
    if shape is not None and mask.shape != tuple(shape):
        (mh, mw), (h, w) = mask.shape, shape
        if abs(mh / mw - h / w) > 0.01 * (h / w):
            raise ValueError(f"Maska {path.name} ma wymiary {mask.shape}, a obraz {tuple(shape)} – "
                             "inna orientacja/proporcje. Ustaw kolumnę mask_transform w CSV "
                             "(np. rot90) lub sprawdź dane poleceniem check_mask_orientation.")
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask


def resize_max_side(img: np.ndarray, max_side: int | None, is_mask: bool = False):
    """Zmniejsza obraz tak, by dłuższy bok miał ≤ ``max_side`` px. Zwraca (obraz, współczynnik).

    Zdjęcia pełnej rozdzielczości (np. CRACK500, 2560×1440) mają pęknięcia szerokie na
    dziesiątki pikseli; po zmniejszeniu pasują do skal filtrów (1–5 px).
    """
    h, w = img.shape[:2]
    if not max_side or max(h, w) <= max_side:
        return img, 1.0
    f = max_side / max(h, w)
    size = (max(1, round(w * f)), max(1, round(h * f)))
    if is_mask:
        # INTER_AREA + próg 0.5 zachowuje cienkie fragmenty lepiej niż NEAREST
        out = cv2.resize(img.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= 0.5
    else:
        out = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return out, f


@dataclass
class Sample:
    """Jeden obraz testowy wraz z opcjonalnymi danymi referencyjnymi."""

    name: str
    image: Path
    mask: Path | None = None
    split: str = ""
    mm_per_px: float | None = None
    manual_length: float | None = None  # mm jeśli podano mm_per_px, inaczej px
    manual_width: float | None = None
    mask_transform: str = ""  # korekta orientacji maski, np. "rot180"

    def load_gt(self, shape: tuple[int, int]) -> np.ndarray:
        """Maska referencyjna dopasowana do obrazu o wymiarach ``shape`` (z korektą orientacji)."""
        return load_mask(self.mask, shape, self.mask_transform)


def _stem_key(p: Path) -> str:
    return _MASK_SUFFIX.sub("", p.stem).lower()


def pair_images_masks(images_dir: str | Path, masks_dir: str | Path | None) -> list[tuple[Path, Path | None]]:
    """Paruje obrazy z maskami po nazwie pliku (ignorując przyrostki _mask/_gt/_label...)."""
    images = sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in IMG_EXT)
    if masks_dir is None:
        return [(p, None) for p in images]
    masks = {_stem_key(p): p for p in Path(masks_dir).iterdir() if p.suffix.lower() in MASK_EXT}
    pairs = []
    for img in images:
        m = masks.get(_stem_key(img))
        if m is not None and m != img:
            pairs.append((img, m))
    return pairs


def build_split_csv(images_dir, masks_dir, out_csv, limit: int | None = None,
                    shuffle: bool = False, seed: int = 0, mm_per_px: float | None = None) -> pd.DataFrame:
    """Tworzy plik CSV zbioru testowego (kolumny: image, mask, mm_per_px, manual_length, manual_width).

    Ścieżki zapisywane są względem katalogu pliku CSV, więc repozytorium można przenosić.
    """
    pairs = pair_images_masks(images_dir, masks_dir)
    if shuffle:
        random.Random(seed).shuffle(pairs)
    if limit:
        pairs = pairs[:limit]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    base = out_csv.parent.resolve()

    def rel(p: Path | None) -> str:
        if p is None:
            return ""
        p = p.resolve()
        try:
            return p.relative_to(base).as_posix()
        except ValueError:
            import os
            return Path(os.path.relpath(p, base)).as_posix()

    df = pd.DataFrame({
        "image": [rel(i) for i, _ in pairs],
        "mask": [rel(m) for _, m in pairs],
        "mm_per_px": mm_per_px if mm_per_px else "",
        "manual_length": "",
        "manual_width": "",
    })
    df.to_csv(out_csv, index=False)
    return df


def _opt_float(v) -> float | None:
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return None
    v = float(v)
    return None if np.isnan(v) else v


def load_split(csv_path: str | Path, split: str | None = None) -> list[Sample]:
    """Wczytuje zbiór testowy z pliku CSV (ścieżki względne liczone od katalogu CSV)."""
    csv_path = Path(csv_path)
    split = split or csv_path.stem
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    base = csv_path.parent
    samples = []
    for row in df.to_dict("records"):
        img = base / row["image"]
        mask = row.get("mask", "")
        samples.append(Sample(
            name=Path(row["image"]).stem,
            image=img,
            mask=(base / mask) if mask else None,
            split=split,
            mm_per_px=_opt_float(row.get("mm_per_px")),
            manual_length=_opt_float(row.get("manual_length")),
            manual_width=_opt_float(row.get("manual_width")),
            mask_transform=row.get("mask_transform", "").strip(),
        ))
    return samples
