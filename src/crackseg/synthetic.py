"""Generator syntetycznych obrazów pęknięć (do testów i demonstracji, zanim pojawią się dane).

Tło: tekstura "kruszywa" + ziarna + gradient oświetlenia (+ opcjonalnie plama i fuga).
Pęknięcie: losowy spacer o płynnie zmieniającym się kierunku i szerokości 1–5 px.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .io import imwrite


def _texture(h, w, rng, base=150, grain=18):
    noise = rng.normal(0, 1, (h, w)).astype(np.float32)
    tex = cv2.GaussianBlur(noise, (0, 0), 1.2) * grain + cv2.GaussianBlur(noise, (0, 0), 6) * grain * 2
    img = base + tex
    # ciemne ziarna kruszywa
    for _ in range(int(h * w / 900)):
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.circle(img, c, int(rng.integers(1, 3)), float(base - rng.integers(25, 55)), -1)
    return img


def _crack_path(h, w, rng, n_steps=None):
    n_steps = n_steps or int(max(h, w) * 1.1)
    side = rng.integers(0, 2)
    if side == 0:
        p = np.array([rng.uniform(0, w * 0.2), rng.uniform(h * 0.2, h * 0.8)])
        ang = rng.uniform(-0.5, 0.5)
    else:
        p = np.array([rng.uniform(w * 0.2, w * 0.8), rng.uniform(0, h * 0.2)])
        ang = np.pi / 2 + rng.uniform(-0.5, 0.5)
    pts = [p.copy()]
    for _ in range(n_steps):
        ang += rng.normal(0, 0.12)
        p = p + np.array([np.cos(ang), np.sin(ang)])
        if not (0 <= p[0] < w and 0 <= p[1] < h):
            break
        pts.append(p.copy())
    return np.array(pts)


def make_crack_image(h=320, w=480, seed=0, difficulty="medium"):
    """Zwraca (obraz BGR uint8, maska bool)."""
    rng = np.random.default_rng(seed)
    grain = {"easy": 10, "medium": 18, "hard": 26}[difficulty]
    img = _texture(h, w, rng, grain=grain)
    mask = np.zeros((h, w), np.uint8)

    max_w = {"easy": 5, "medium": 4, "hard": 3}[difficulty]
    n_cracks = {"easy": 1, "medium": 2, "hard": 2}[difficulty]
    for _ in range(n_cracks):
        pts = _crack_path(h, w, rng)
        width = np.clip(np.cumsum(rng.normal(0, 0.15, len(pts))) + rng.uniform(1.5, max_w), 1, max_w)
        depth = {"easy": 80, "medium": 60, "hard": 40}[difficulty]
        for (x0, y0), (x1, y1), wd in zip(pts[:-1], pts[1:], width):
            t = max(1, int(round(wd)))
            cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), float(150 - depth), t, cv2.LINE_8)
            cv2.line(mask, (int(x0), int(y0)), (int(x1), int(y1)), 1, t, cv2.LINE_8)

    if difficulty in ("medium", "hard"):  # plama (fałszywy alarm dla progowania)
        c = (int(rng.integers(w // 4, 3 * w // 4)), int(rng.integers(h // 4, 3 * h // 4)))
        cv2.ellipse(img, c, (int(rng.integers(15, 30)), int(rng.integers(10, 20))), 0, 0, 360, 95.0, -1)
    if difficulty == "hard":  # cień + fuga (prosta krawędź płyty)
        x = int(rng.integers(w // 5, 4 * w // 5))
        img[:, x:x + 2] -= 25
        yy, xx = np.mgrid[0:h, 0:w]
        img *= 1 - 0.35 * (xx > w * 0.6) * (yy < h * 0.5)

    yy, xx = np.mgrid[0:h, 0:w]  # gradient oświetlenia
    img *= 0.75 + 0.5 * (xx / w) * (0.6 + 0.4 * yy / h)
    img = cv2.GaussianBlur(img, (3, 3), 0.6)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), mask.astype(bool)


def generate_dataset(out_dir: str | Path, n_per_split: int = 10, seed: int = 0,
                     negatives: int = 5) -> list[Path]:
    """Tworzy syntetyczne zbiory easy/medium/hard (+ obrazy bez pęknięć) z plikami CSV."""
    out_dir = Path(out_dir)
    csvs = []
    for k, diff in enumerate(("easy", "medium", "hard")):
        rows = []
        for i in range(n_per_split):
            img, mask = make_crack_image(seed=seed + 1000 * k + i, difficulty=diff)
            ip, mp = f"images/{diff}_{i:03d}.png", f"masks/{diff}_{i:03d}.png"
            imwrite(out_dir / ip, img)
            imwrite(out_dir / mp, mask)
            rows.append({"image": ip, "mask": mp})
        csvs.append(_write_csv(rows, out_dir / f"{diff}.csv"))
    rows = []
    for i in range(negatives):  # osobny zbiór obrazów bez pęknięć (fałszywe alarmy)
        rng = np.random.default_rng(seed + 9000 + i)
        img = np.clip(_texture(320, 480, rng, grain=18), 0, 255).astype(np.uint8)
        ip = f"images/negative_{i:03d}.png"
        imwrite(out_dir / ip, img)
        rows.append({"image": ip, "mask": ""})
    if rows:
        csvs.append(_write_csv(rows, out_dir / "negatives.csv"))
    return csvs


def _write_csv(rows, path: Path) -> Path:
    pd.DataFrame(rows).assign(mm_per_px="", manual_length="", manual_width="").to_csv(path, index=False)
    return path
