"""crackseg – klasyczna segmentacja i pomiar pęknięć (bez sieci neuronowych)."""

from .pipeline import PipelineConfig, PreprocConfig, run_pipeline
from .methods import METHODS
from .measure import measure_cracks, mm_per_px_from_reference
from .metrics import segmentation_metrics

__all__ = [
    "PipelineConfig",
    "PreprocConfig",
    "run_pipeline",
    "METHODS",
    "measure_cracks",
    "mm_per_px_from_reference",
    "segmentation_metrics",
]
