from __future__ import annotations

from aquaflip.config import SimConfig
from aquaflip.export.base import Exporter, NullExporter
from aquaflip.export.npz import NpzExporter

__all__ = ["Exporter", "NpzExporter", "NullExporter", "make_exporter"]


def make_exporter(cfg: SimConfig) -> Exporter:
    if cfg.exporter == "none":
        return NullExporter()
    if cfg.exporter == "npz":
        return NpzExporter(cfg)
    raise ValueError(f"unknown exporter {cfg.exporter!r}")
