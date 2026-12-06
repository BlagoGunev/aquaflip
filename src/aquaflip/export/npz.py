"""Per-frame particle export as compressed NumPy archives.

Writes ``<output_dir>/frame_00000.npz`` ... with arrays ``x`` (positions, (N, dim)) and
``v`` (velocities, (N, dim)), plus ``meta.json`` describing the run. Later stages
(pysplashsurf meshing, Blender, SPlisHSPlasH comparison) read from these files.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np

from aquaflip.config import SimConfig
from aquaflip.state import FluidState


class NpzExporter:
    def __init__(self, cfg: SimConfig):
        self.dir = cfg.output_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = asdict(cfg) | {"output_dir": str(cfg.output_dir), "frame_dt": cfg.dt * cfg.substeps}
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))

    def path(self, frame: int):
        return self.dir / f"frame_{frame:05d}.npz"

    def write(self, state: FluidState, frame: int) -> None:
        arrays = {"x": state.positions(), "v": state.velocities()}
        if state.body is not None:
            # the ball: one position and one velocity per frame
            arrays["body_pos"] = state.body.pos.to_numpy()
            arrays["body_vel"] = state.body.vel.to_numpy()
        np.savez_compressed(self.path(frame), **arrays)

    def close(self) -> None:
        pass
