"""Measure whether the water keeps its volume, headless.

    uv run python scripts/measure_volume.py <dim> <scene> <seconds> [option=value ...]

Examples (the numbers in docs/volume_loss_fix.md come from these):

    uv run python scripts/measure_volume.py 2 aquarium 10 jet_accel=5
    uv run python scripts/measure_volume.py 2 dam_break 10 density_strength=0
    uv run python scripts/measure_volume.py 3 dam_break 8

Columns: wet = cells with particles relative to t=0 (1 = no loss; reads high while the water
splashes), ppc = particles per wet cell (start: 4 in 2D, 8 in 3D; higher = compressed),
level = settled water height from the mean particle height (only exact at rest),
vmean = mean particle speed (still water should stay near 0).
"""

import sys

import numpy as np
import taichi as ti

from aquaflip import diagnostics as dg
from aquaflip.app import App
from aquaflip.config import SimConfig


def main() -> None:
    dim, scene, seconds = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
    options = {}
    for arg in sys.argv[4:]:
        key, value = arg.split("=")
        options[key] = type(getattr(SimConfig, key))(value)

    ti.init(arch=ti.gpu, random_seed=0, log_level=ti.WARN)
    cfg = SimConfig(dim=dim, scene=scene, visualizer="none", frames=1, **options)
    app = App.from_config(cfg)
    x0 = app.state.positions()
    wet0 = dg.wet_cells(x0, cfg)
    frames = round(seconds / (cfg.dt * cfg.substeps))
    print(
        f"{dim}D {scene} res={cfg.res} {options}  expected level={dg.expected_level(x0, cfg):.3f}"
    )
    for frame in range(1, frames + 1):
        app.step_frame()
        if frame % max(1, frames // 5) == 0 or frame == frames:
            x, v = app.state.positions(), app.state.velocities()
            print(
                f"  t={frame * cfg.dt * cfg.substeps:5.2f}s"
                f"  wet={dg.wet_cells(x, cfg) / wet0:.3f}"
                f"  ppc={dg.particles_per_wet_cell(x, cfg):.2f}"
                f"  level={dg.settled_level(x, cfg):.3f}"
                f"  vmean={np.linalg.norm(v, axis=1).mean():.4f}"
            )


if __name__ == "__main__":
    main()
