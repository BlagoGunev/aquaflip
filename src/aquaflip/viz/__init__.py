from __future__ import annotations

from aquaflip.config import SimConfig
from aquaflip.state import FluidState
from aquaflip.viz.base import NullVisualizer, Visualizer

__all__ = ["NullVisualizer", "Visualizer", "make_visualizer"]


def make_visualizer(cfg: SimConfig, state: FluidState) -> Visualizer:
    # Imported lazily so headless runs never touch the windowing code.
    if cfg.visualizer == "ggui":
        from aquaflip.viz.taichi_ggui import TaichiVisualizer

        return TaichiVisualizer(cfg, state)
    if cfg.visualizer == "blender":
        from aquaflip.viz.blender import BlenderVisualizer

        return BlenderVisualizer(cfg, state)
    if cfg.visualizer == "none":
        return NullVisualizer()
    raise ValueError(f"unknown visualizer {cfg.visualizer!r}")
