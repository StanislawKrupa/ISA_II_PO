"""Interfejs wiersza poleceń: ``uv run crackseg <komenda> ...``"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .methods import METHODS
from .pipeline import PipelineConfig, ablation_configs, default_configs


def _load_cfg(args) -> PipelineConfig:
    cfg = PipelineConfig()
    if getattr(args, "config", None):
        cfg = PipelineConfig.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))
    if getattr(args, "method", None):
        cfg.method = args.method
    for kv in getattr(args, "set", None) or []:
        k, _, v = kv.partition("=")
        cfg = cfg.with_param(k, _parse_value(v))
    return cfg


def _parse_value(v: str):
    try:
        val = json.loads(v)
    except json.JSONDecodeError:
        return v
    return tuple(val) if isinstance(val, list) else val


def _samples(paths):
    from .io import load_split
    out = []
    for p in paths:
        out += load_split(p)
    if not out:
        sys.exit("Brak obrazów w podanych plikach CSV")
    return out


def cmd_segment(args):
    from .io import imread, imwrite, resize_max_side
    from .measure import measure_cracks, mm_per_px_from_reference
    from .pipeline import run_pipeline
    from .visualize import annotate, overlay

    cfg = _load_cfg(args)
    scale = args.mm_per_px
    if scale is None and args.ref_px and args.ref_mm:
        scale = mm_per_px_from_reference(args.ref_px, args.ref_mm)
    out = Path(args.out)
    for path in args.images:
        img, f = resize_max_side(imread(path), args.max_side)
        res = run_pipeline(img, cfg)
        cracks, summ, skel = measure_cracks(res.mask, scale / f if scale else None, args.min_length)
        stem = Path(path).stem
        unit = "mm" if scale else "px"
        imwrite(out / f"{stem}_mask.png", res.mask)
        imwrite(out / f"{stem}_overlay.png", annotate(overlay(img, res.mask, skel), cracks, unit))
        if res.response is not None:
            imwrite(out / f"{stem}_response.png", (res.response * 255).astype("uint8"))
        cracks.to_csv(out / f"{stem}_cracks.csv", index=False)
        print(f"{path}: metoda={cfg.method}, pęknięć={summ['n_cracks']}, "
              f"długość={summ[f'total_length_{unit}']:.1f} {unit}, "
              f"śr. szerokość={summ[f'mean_width_{unit}']:.2f} {unit}, "
              f"maks. szerokość={summ[f'max_width_{unit}']:.2f} {unit}, czas={res.total_time:.3f} s")
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2, default=list), encoding="utf-8")


def cmd_evaluate(args):
    from .experiments import evaluate, save_report, summarize

    methods = list(METHODS) if args.methods == ["all"] else args.methods
    if args.configs:  # konfiguracje z plików JSON (nazwa = nazwa pliku)
        configs = {Path(c).stem: PipelineConfig.from_dict(json.loads(Path(c).read_text(encoding="utf-8")))
                   for c in args.configs}
    else:
        configs = ablation_configs(methods) if args.ablation else default_configs(methods)
    df = evaluate(_samples(args.splits), configs, args.tol, Path(args.out) / "vis" if args.save_vis else None,
                  max_side=args.max_side)
    summary = summarize(df)
    save_report(df, summary, args.out)
    cols = [c for c in ("split", "config", "precision_micro", "recall_micro", "f1_micro",
                        "iou_tol_micro", "false_alarm_rate", "time_mean_s") if c in summary]
    print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nWyniki zapisano w {args.out}")


def cmd_sweep(args):
    from .experiments import sweep
    from .visualize import plot_sweep

    cfg = _load_cfg(args)
    values = [_parse_value(v) for v in args.values]
    res = sweep(_samples(args.splits), cfg, args.param, values, args.tol, args.max_side)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{cfg.method}_{args.param.replace('.', '-')}"
    res.to_csv(out / f"sweep_{tag}.csv", index=False)
    if "f1_micro" in res:
        plot_sweep(res[res.f1_micro.notna()], args.param, "f1_micro", out / f"sweep_{tag}.png")
    cols = [c for c in ("split", "value", "precision_micro", "recall_micro", "f1_micro",
                        "false_alarm_rate") if c in res]
    print(res[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def cmd_make_split(args):
    from .io import build_split_csv
    df = build_split_csv(args.images, args.masks, args.out, args.limit, args.shuffle, args.seed, args.mm_per_px)
    print(f"Zapisano {len(df)} obrazów do {args.out}")


def cmd_synth(args):
    from .synthetic import generate_dataset
    for p in generate_dataset(args.out, args.n, args.seed, args.negatives):
        print(f"Utworzono {p}")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # polskie znaki w konsoli Windows
        try:
            stream.reconfigure(encoding="utf-8")
        except AttributeError:
            pass
    import matplotlib
    matplotlib.use("Agg")  # wykresy tylko do plików
    p = argparse.ArgumentParser(prog="crackseg", description="Segmentacja i pomiar pęknięć – metody klasyczne")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_cfg(sp):
        sp.add_argument("--method", choices=list(METHODS))
        sp.add_argument("--config", help="plik JSON z konfiguracją potoku")
        sp.add_argument("--set", nargs="*", metavar="PARAM=WARTOŚĆ",
                        help='nadpisanie parametru, np. min_elongation=4 "method_params.sigmas=[1,2,3]"')

    s = sub.add_parser("segment", help="segmentacja i pomiar pęknięć na zdjęciach")
    s.add_argument("images", nargs="+")
    add_cfg(s)
    s.add_argument("--out", default="results/segment")
    s.add_argument("--mm-per-px", type=float, help="skala [mm/px]")
    s.add_argument("--ref-px", type=float, help="długość obiektu referencyjnego na zdjęciu [px]")
    s.add_argument("--ref-mm", type=float, help="rzeczywista długość obiektu referencyjnego [mm]")
    s.add_argument("--max-side", type=int, help="zmniejsz obraz: dłuższy bok ≤ N px (np. 640 dla CRACK500)")
    s.add_argument("--min-length", type=float, default=0.0, help="pomiń pęknięcia krótsze niż [px]")
    s.set_defaults(func=cmd_segment)

    e = sub.add_parser("evaluate", help="porównanie metod na zbiorach testowych")
    e.add_argument("--splits", nargs="+", required=True, help="pliki CSV zbiorów (np. data/splits/easy.csv)")
    e.add_argument("--methods", nargs="+", default=["all"])
    e.add_argument("--configs", nargs="+", help="pliki JSON konfiguracji, np. configs/crack500/*.json")
    e.add_argument("--tol", type=float, default=2.0)
    e.add_argument("--max-side", type=int, help="zmniejsz obraz: dłuższy bok ≤ N px (np. 640 dla CRACK500)")
    e.add_argument("--ablation", action="store_true", help="warianty przetwarzania wstępnego")
    e.add_argument("--save-vis", action="store_true", help="zapisz nakładki, mapy błędów, porównania")
    e.add_argument("--out", default="results/evaluate")
    e.set_defaults(func=cmd_evaluate)

    w = sub.add_parser("sweep", help="wpływ jednego parametru na wyniki")
    w.add_argument("--splits", nargs="+", required=True)
    add_cfg(w)
    w.add_argument("--param", required=True, help='np. "min_elongation", "preproc.clahe_clip", "method_params.ksizes"')
    w.add_argument("--values", nargs="+", required=True, help="wartości (JSON), np. 2 4 8 lub [11] [15] [21]")
    w.add_argument("--tol", type=float, default=2.0)
    w.add_argument("--max-side", type=int, help="zmniejsz obraz: dłuższy bok ≤ N px (np. 640 dla CRACK500)")
    w.add_argument("--out", default="results/sweep")
    w.set_defaults(func=cmd_sweep)

    m = sub.add_parser("make-split", help="utwórz plik CSV zbioru testowego z katalogów obrazów i masek")
    m.add_argument("--images", required=True)
    m.add_argument("--masks", help="katalog masek (pomiń dla obrazów bez pęknięć)")
    m.add_argument("--out", required=True)
    m.add_argument("--limit", type=int)
    m.add_argument("--shuffle", action="store_true")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--mm-per-px", type=float)
    m.set_defaults(func=cmd_make_split)

    g = sub.add_parser("synth", help="wygeneruj syntetyczne obrazy testowe")
    g.add_argument("--out", default="data/synthetic")
    g.add_argument("--n", type=int, default=10)
    g.add_argument("--negatives", type=int, default=5)
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(func=cmd_synth)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
