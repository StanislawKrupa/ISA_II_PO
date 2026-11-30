"""Eksperymenty: porównanie metod na zbiorach testowych, analiza parametrów, tabele i wykresy."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .io import Sample, imread, imwrite, load_mask, resize_max_side
from .measure import measure_cracks
from .metrics import error_map, prf_from_counts, segmentation_metrics
from .pipeline import PipelineConfig, run_pipeline
from .visualize import comparison_figure, overlay, plot_metric_by_split


def evaluate(samples: list[Sample], configs: dict[str, PipelineConfig], tol: float = 2.0,
             vis_dir: str | Path | None = None, progress: bool = True,
             max_side: int | None = None) -> pd.DataFrame:
    """Uruchamia każdą konfigurację na każdym obrazie. Zwraca tabelę: wiersz = (obraz, konfiguracja).

    ``max_side`` – zmniejszenie obrazu i maski referencyjnej (dłuższy bok w px) przed
    przetwarzaniem; skala mm/px i ręczne pomiary w px są odpowiednio przeliczane.
    """
    rows = []
    it = tqdm(samples, desc="obrazy", disable=not progress)
    for s in it:
        img = imread(s.image)
        gt = load_mask(s.mask, img.shape[:2])
        img, f = resize_max_side(img, max_side)
        gt, _ = resize_max_side(gt, max_side, is_mask=True)
        mm_per_px = s.mm_per_px / f if s.mm_per_px else None
        px_scale = 1.0 if s.mm_per_px else f  # ręczne pomiary w px -> nowa rozdzielczość
        masks = {}
        for name, cfg in configs.items():
            res = run_pipeline(img, cfg)
            masks[name] = res.mask
            m = segmentation_metrics(res.mask, gt, tol)
            _, summ, _ = measure_cracks(res.mask, mm_per_px)
            row = {"split": s.split, "image": s.name, "config": name, "method": cfg.method,
                   "has_crack": bool(gt.any()), **m, "time_s": res.total_time,
                   **{f"time_{k}": v for k, v in res.times.items()}, **summ}
            # błąd pomiaru względem pomiaru ręcznego (mm jeśli znana skala, inaczej px)
            unit = "mm" if s.mm_per_px else "px"
            if s.manual_length is not None:
                manual = s.manual_length * px_scale
                row["length_err"] = summ[f"total_length_{unit}"] - manual
                row["length_rel_err"] = row["length_err"] / manual if manual else np.nan
            if s.manual_width is not None:
                row["width_err"] = summ[f"mean_width_{unit}"] - s.manual_width * px_scale
            rows.append(row)

            if vis_dir:
                d = Path(vis_dir) / s.split / name.replace("/", "_")
                imwrite(d / f"{s.name}_overlay.png", overlay(img, res.mask))
                if gt.any():
                    imwrite(d / f"{s.name}_errors.png", error_map(res.mask, gt, tol))
        if vis_dir:
            comparison_figure(img, gt if s.mask else None, masks,
                              Path(vis_dir) / s.split / f"{s.name}_compare.png", title=s.name)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Agregacja po (zbiór, konfiguracja).

    - ``*_micro`` – z sumy liczników po wszystkich obrazach z pęknięciami,
    - ``*_macro`` – średnia metryk obrazów,
    - ``false_alarm_rate`` – odsetek obrazów BEZ pęknięć, na których coś wykryto.
    """
    out = []
    for (split, cfg), g in df.groupby(["split", "config"], sort=False):
        pos, neg = g[g.has_crack], g[~g.has_crack]
        row = {"split": split, "config": cfg, "method": g["method"].iloc[0],
               "n_images": len(g), "n_negative": len(neg)}
        if len(pos):
            micro = prf_from_counts(pos.n_pred.sum(), pos.n_gt.sum(), pos.tp_pred.sum(), pos.tp_gt.sum())
            row.update({f"{k}_micro": v for k, v in micro.items()})
            for k in ("precision", "recall", "f1", "iou", "iou_tol"):
                row[f"{k}_macro"] = pos[k].mean()
            row["f1_std"] = pos["f1"].std()
        if len(neg):
            row["false_alarm_rate"] = (neg.n_pred > 0).mean()
            row["fp_ratio_neg"] = neg.fp_ratio.mean()
        row["time_mean_s"] = g.time_s.mean()
        for c in ("length_err", "width_err"):
            if c in g and g[c].notna().any():
                row[f"{c}_mae"] = g[c].abs().mean()
        if "length_rel_err" in g and g["length_rel_err"].notna().any():
            row["length_mape_%"] = 100 * g["length_rel_err"].abs().mean()
        out.append(row)
    return pd.DataFrame(out)


def sweep(samples: list[Sample], base: PipelineConfig, param: str, values: list, tol: float = 2.0,
          max_side: int | None = None) -> pd.DataFrame:
    """Analiza wpływu jednego parametru: dla każdej wartości liczy podsumowanie na każdym zbiorze."""
    configs = {f"{param}={v}": base.with_param(param, v) for v in values}
    df = evaluate(samples, configs, tol, max_side=max_side)
    summ = summarize(df)
    summ["param"] = param
    summ["value"] = summ["config"].str.split("=", n=1).str[1]
    return summ


def save_report(df: pd.DataFrame, summary: pd.DataFrame, out_dir: str | Path) -> None:
    """Zapisuje tabele CSV, tabelę LaTeX do sprawozdania i wykresy."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_image.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)

    cols = [c for c in ("split", "config", "precision_micro", "recall_micro", "f1_micro",
                        "iou_tol_micro", "false_alarm_rate", "time_mean_s") if c in summary]
    summary[cols].to_latex(out / "summary.tex", index=False, float_format="%.3f", na_rep="--")

    has_pos = "f1_micro" in summary and summary["f1_micro"].notna().any()
    if has_pos:
        s = summary[summary["f1_micro"].notna()]
        plot_metric_by_split(s, "f1_micro", out / "f1_by_split.png", "F1 (tolerancja 2 px)")
        plot_metric_by_split(s, "iou_tol_micro", out / "iou_by_split.png", "IoU (tolerancja 2 px)")
    plot_metric_by_split(summary, "time_mean_s", out / "time_by_split.png", "średni czas na obraz [s]")
    if "false_alarm_rate" in summary and summary["false_alarm_rate"].notna().any():
        s = summary[summary["false_alarm_rate"].notna()]
        plot_metric_by_split(s, "false_alarm_rate", out / "false_alarms.png",
                             "odsetek obrazów bez pęknięć z fałszywym alarmem")


def worst_cases(df: pd.DataFrame, config: str, n: int = 5) -> pd.DataFrame:
    """Najgorsze obrazy dla danej konfiguracji – do omówienia przypadków niepowodzeń."""
    g = df[(df.config == config) & df.has_crack]
    return g.nsmallest(n, "f1")[["split", "image", "precision", "recall", "f1"]]
