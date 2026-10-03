"""Lightweight benchmark interfaces; optional models are imported separately."""

from .data import BenchmarkData, DataView
from .protocol import consecutive_starts, consecutive_windows, fit_ridge

__version__ = "0.1.0"
__all__ = [
    "BenchmarkData",
    "DataView",
    "consecutive_starts",
    "consecutive_windows",
    "fit_ridge",
]
