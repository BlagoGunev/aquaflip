"""Blender integration (planned, not implemented).

Planned pipeline from the tech-stack doc: per-frame particle exports -> pysplashsurf surface
meshes (OBJ) -> Blender 4.x with the Stop-motion-OBJ add-on, plus a small Blender script that
keyframes the rigid bodies from their exported positions. It is an offline renderer, so it will
likely work from the exporter's files rather than draw live frames.
"""

from __future__ import annotations

from aquaflip.config import SimConfig
from aquaflip.state import FluidState


class BlenderVisualizer:
    def __init__(self, cfg: SimConfig, state: FluidState):
        raise NotImplementedError(
            "The Blender visualizer is not implemented yet. Use --viz ggui, or --viz none "
            "with --export npz to write frames for offline rendering."
        )

    def render(self, state: FluidState, frame: int) -> bool:
        raise NotImplementedError

    def close(self) -> None:
        pass
