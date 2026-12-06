"""Wizualizacja wyników na obrazie wejściowym oraz wykresy porównawcze."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# stała kolejność kolorów kategorii -> kolor zawsze przypisany do metody, nie do pozycji
METHOD_COLORS = {
    "blackhat": "#257de0",
    "frangi": "#f47230",
    "gabor": "#00b894",
    "canny": "#f2a600",
    "sauvola": "#ee7fac",
    "linear_blackhat": "#008a17",
    "fusion": "#6a4ce2",
}
_EXTRA = ["#008a17", "#6a4ce2", "#ec4647"]


def _color(name: str, i: int) -> str:
    base = name.split("/")[0]
    return METHOD_COLORS.get(base, _EXTRA[i % len(_EXTRA)])


def to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()


def overlay(image: np.ndarray, mask: np.ndarray, skel: np.ndarray | None = None,
            color=(0, 0, 255), alpha: float = 0.5) -> np.ndarray:
    """Nakłada maskę (czerwona, półprzezroczysta) i szkielet (żółty) na obraz."""
    out = to_bgr(image)
    m = mask.astype(bool)
    out[m] = ((1 - alpha) * out[m] + alpha * np.array(color)).astype(np.uint8)
    if skel is not None:
        out[skel.astype(bool)] = (0, 255, 255)
    return out


def annotate(image_bgr: np.ndarray, cracks: pd.DataFrame, unit: str = "px", max_labels: int = 15) -> np.ndarray:
    """Podpisuje najdłuższe pęknięcia: numer, długość, średnia szerokość."""
    out = image_bgr.copy()
    if cracks is None or cracks.empty:
        return out
    lcol, wcol = (f"length_{unit}", f"mean_width_{unit}")
    scale = max(0.35, min(out.shape[:2]) / 900)
    for _, r in cracks.sort_values("length_px", ascending=False).head(max_labels).iterrows():
        txt = f"#{int(r['id'])} L={r[lcol]:.1f} W={r[wcol]:.1f} {unit}"
        org = (int(r["cx"]), int(r["cy"]))
        cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def comparison_figure(image: np.ndarray, gt: np.ndarray | None, masks: dict[str, np.ndarray],
                      out_path: str | Path | None = None, title: str = ""):
    """Para/rząd obrazów wejście–wyjście: obraz, maska referencyjna, maski metod."""
    panels = [("wejście", cv2.cvtColor(to_bgr(image), cv2.COLOR_BGR2RGB), None)]
    if gt is not None:
        panels.append(("referencja", gt, "gray"))
    panels += [(k, v, "gray") for k, v in masks.items()]
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.2))
    for ax, (name, img, cmap) in zip(np.atleast_1d(axes), panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
    return fig


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#666666")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_metric_by_split(summary: pd.DataFrame, metric: str = "f1_micro",
                         out_path: str | Path | None = None, ylabel: str | None = None):
    """Słupki pogrupowane: oś X = zbiór testowy, kolor = metoda."""
    piv = summary.pivot(index="split", columns="config", values=metric)
    splits_order = [s for s in ("easy", "medium", "hard", "latwy", "sredni", "trudny") if s in piv.index]
    piv = piv.reindex(splits_order + [s for s in piv.index if s not in splits_order])
    n_cfg = len(piv.columns)
    x = np.arange(len(piv.index))
    width = 0.8 / max(n_cfg, 1)
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(x) + 0.5 * n_cfg), 4))
    for i, cfg in enumerate(piv.columns):
        ax.bar(x + (i - (n_cfg - 1) / 2) * width, piv[cfg].values, width * 0.9,
               label=cfg, color=_color(cfg, i), edgecolor="white", linewidth=1)
    ax.set_xticks(x, piv.index)
    ax.set_ylabel(ylabel or metric, color="#191919")
    if metric.startswith(("f1", "precision", "recall", "iou")):
        ax.set_ylim(0, 1)
    _style(ax)
    ax.legend(frameon=False, ncol=min(n_cfg, 5), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_sweep(sweep_df: pd.DataFrame, param: str, metric: str = "f1_micro",
               out_path: str | Path | None = None):
    """Wpływ parametru na metrykę – jedna linia na zbiór testowy."""
    fig, ax = plt.subplots(figsize=(6, 4))
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    for i, (split, g) in enumerate(sweep_df.groupby("split", sort=False)):
        g = g.reset_index(drop=True)
        ax.plot(range(len(g)), g[metric], marker="o", markersize=7, linewidth=2,
                color=palette[i % len(palette)], label=split)
    labels = sweep_df.drop_duplicates("value")["value"].astype(str).tolist()
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel(param, color="#191919")
    ax.set_ylabel(metric, color="#191919")
    _style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return fig
