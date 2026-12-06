"""Pełny potok: przetwarzanie wstępne -> wzmocnienie -> binaryzacja -> post-processing."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .methods import METHODS
from .postprocess import binarize, postprocess
from .preprocessing import PreprocConfig, preprocess


@dataclass
class PipelineConfig:
    method: str = "frangi"
    method_params: dict = field(default_factory=dict)
    preproc: PreprocConfig = field(default_factory=PreprocConfig)
    threshold: str = "hysteresis"    # "hysteresis" | "otsu" | "fixed"
    high: float | None = None        # None = max(Otsu, percentyl high_pct); dla "fixed" wymagany
    high_pct: float | None = 98.0
    low_ratio: float = 0.7
    min_area: int = 30
    min_elongation: float = 5.0
    min_length: float = 25.0
    max_gap: float = 5.0
    # klasyfikacja obiektów po segmentacji (patrz objects.py): None | "rule" | "rf"
    object_filter: str | None = None
    object_rule: dict = field(default_factory=dict)   # np. {"resp_mean": 0.8}
    object_model: str | None = None                   # ścieżka do modelu RF (pickle)
    object_threshold: float | None = None             # próg prawdopodobieństwa RF (None = z modelu)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PipelineConfig":
        d = dict(d)
        pre = d.pop("preproc", None)
        cfg = cls(**d)
        if pre is not None:
            cfg.preproc = pre if isinstance(pre, PreprocConfig) else PreprocConfig(**pre)
        return cfg

    def with_param(self, path: str, value) -> "PipelineConfig":
        """Kopia konfiguracji ze zmienionym parametrem, np. ``"preproc.clahe_clip"``,
        ``"method_params.sigmas"`` albo ``"min_elongation"``."""
        head, _, rest = path.partition(".")
        if not rest:
            return replace(self, **{head: value})
        if head == "preproc":
            return replace(self, preproc=replace(self.preproc, **{rest: value}))
        if head == "method_params":
            return replace(self, method_params={**self.method_params, rest: value})
        if head == "object_rule":
            return replace(self, object_rule={**self.object_rule, rest: value})
        raise ValueError(f"Nieznany parametr: {path}")


@dataclass
class PipelineResult:
    gray: np.ndarray
    response: np.ndarray | None
    raw_mask: np.ndarray
    mask: np.ndarray
    times: dict

    @property
    def total_time(self) -> float:
        return sum(self.times.values())


def run_pipeline(image: np.ndarray, cfg: PipelineConfig | None = None) -> PipelineResult:
    cfg = cfg or PipelineConfig()
    if cfg.method not in METHODS:
        raise ValueError(f"Nieznana metoda '{cfg.method}'. Dostępne: {', '.join(METHODS)}")
    fn, kind = METHODS[cfg.method]
    times = {}

    t = time.perf_counter()
    gray = preprocess(image, cfg.preproc)
    times["preproc"] = time.perf_counter() - t

    t = time.perf_counter()
    out = fn(gray, **cfg.method_params)
    times["enhance"] = time.perf_counter() - t

    t = time.perf_counter()
    if kind == "response":
        response = out
        raw = binarize(response, cfg.threshold, cfg.high, cfg.low_ratio, cfg.high_pct)
    else:
        response, raw = None, out.astype(bool)
    times["threshold"] = time.perf_counter() - t

    t = time.perf_counter()
    mask = postprocess(raw, cfg.min_area, cfg.min_elongation, cfg.max_gap, cfg.min_length)
    times["postproc"] = time.perf_counter() - t

    if cfg.object_filter:
        from .objects import filter_objects_by_class

        t = time.perf_counter()
        mask = filter_objects_by_class(mask, gray, response, cfg.object_filter, cfg.object_rule,
                                       cfg.object_model, cfg.object_threshold)
        times["objects"] = time.perf_counter() - t
    return PipelineResult(gray, response, raw, mask, times)


def default_configs(methods=None) -> dict[str, PipelineConfig]:
    """Domyślne konfiguracje do porównania metod."""
    methods = methods or list(METHODS)
    return {m: PipelineConfig(method=m) for m in methods}


PREPROC_VARIANTS = {
    "full": PreprocConfig(),
    "no_illum": PreprocConfig(illumination=None),
    "no_clahe": PreprocConfig(clahe=False),
    "no_median": PreprocConfig(median_ksize=0),
    "none": PreprocConfig(illumination=None, clahe=False, median_ksize=0),
}


def ablation_configs(methods=None) -> dict[str, PipelineConfig]:
    """Konfiguracje do analizy wpływu przetwarzania wstępnego (metoda × wariant)."""
    methods = methods or list(METHODS)
    return {f"{m}/{v}": PipelineConfig(method=m, preproc=p)
            for m in methods for v, p in PREPROC_VARIANTS.items()}
