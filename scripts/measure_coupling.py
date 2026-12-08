"""Measure the one-way coupling (part B): a ball on a fixed path pushes the water, headless.

    uv run python scripts/measure_coupling.py <dim> <path> <seconds> [gui] [option=value ...]

Paths (the ball ignores gravity and the water, see aquaflip/sim/scripted_body.py):

    sway    fully under water, back and forth along x (0.25 to either side, every 2 s)
    plunge  from above the water down to y = 0.35 and back out (every 3 s)

Examples (the numbers in docs/solid_to_fluid.md come from these):

    uv run python scripts/measure_coupling.py 2 sway 10
    uv run python scripts/measure_coupling.py 2 plunge 9
    uv run python scripts/measure_coupling.py 3 sway 4 res=32
    uv run python scripts/measure_coupling.py 2 sway 10 gui       # watch it

Columns: ppc = particles per wet cell (start: 4 in 2D, 8 in 3D; higher = compressed),
pushed = particles the push-out had to move per step (how much of the work the safety net
does instead of the grid), wetted = share of the cells next to the ball that hold water
while it is under the surface (1 = no gap around the ball), vmean = mean particle speed.
"""

import sys

import numpy as np
import taichi as ti

from aquaflip import diagnostics as dg
from aquaflip.app import App
from aquaflip.config import SimConfig
from aquaflip.sim.scripted_body import ScriptedBody, plunge, sway
from aquaflip.state import SOLID

RADIUS = 0.08


def make_path(name: str, dim: int):
    centre = [0.5] * dim
    if name == "sway":
        centre[1] = 0.35
        return sway(centre, amplitude=0.25, period=2.0)
    if name == "plunge":
        centre[1] = 0.85
        return plunge(centre, depth=0.5, period=3.0)
    raise SystemExit(f"unknown path {name!r}, use sway or plunge")


def wetted(app: App) -> float:
    """Share of the non-solid cells next to the body that are wet, below y = 0.6 (so a ball
    crossing the surface isn't counted as dry)."""
    cell_type = app.state.cell_type.to_numpy()
    res, dim = app.cfg.res, app.cfg.dim
    body = cell_type == SOLID
    interior = tuple(slice(1, res - 1) for _ in range(dim))
    walls = np.ones_like(body)
    walls[interior] = False
    body &= ~walls
    near = np.zeros_like(body)
    for d in range(dim):
        near |= np.roll(body, 1, axis=d) | np.roll(body, -1, axis=d)
    near &= cell_type != SOLID
    centres_y = (np.indices(cell_type.shape)[1] + 0.5) * app.cfg.dx
    near &= centres_y < 0.6
    if not near.any():
        return float("nan")
    wet = np.zeros_like(body)
    cells = np.floor(app.state.positions() / app.cfg.dx).astype(int)
    wet[tuple(cells.T)] = True
    return float(np.mean(wet[near]))


def main() -> None:
    dim, path_name, seconds = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
    gui = "gui" in sys.argv[4:]
    options = {}
    for arg in sys.argv[4:]:
        if arg == "gui":
            continue
        key, value = arg.split("=")
        options[key] = type(getattr(SimConfig, key))(value)

    ti.init(arch=ti.gpu, random_seed=0, log_level=ti.WARN)
    cfg = SimConfig(
        dim=dim, scene="aquarium", visualizer="ggui" if gui else "none", frames=1, **options
    )
    body = ScriptedBody(dim, RADIUS, make_path(path_name, dim), wall=cfg.dx)
    app = App.from_config(cfg, body=body)

    # count what the push-out has to do: wrap it, measure, then call the real one
    pushed = []
    push = app.solver.push_particles_out_of_body

    def counting_push(state):
        pushed.append(int(np.sum(body.sdf_of_points(state.positions()) < 0)))
        push(state)

    app.solver.push_particles_out_of_body = counting_push

    frames = round(seconds / (cfg.dt * cfg.substeps))
    print(f"{dim}D {path_name} res={cfg.res} {options}  particles={app.state.num_particles}")
    for frame in range(1, frames + 1):
        app.step_frame()
        if gui and not app.visualizer.render(app.state, frame):
            break
        if frame % max(1, frames // 10) == 0 or frame == frames:
            x, v = app.state.positions(), app.state.velocities()
            print(
                f"  t={frame * cfg.dt * cfg.substeps:5.2f}s"
                f"  ball y={body.pos[None][1]:.2f}"
                f"  ppc={dg.particles_per_wet_cell(x, cfg):.2f}"
                f"  pushed={np.mean(pushed):6.1f}/step"
                f"  wetted={wetted(app):.2f}"
                f"  vmean={np.linalg.norm(v, axis=1).mean():.3f}"
            )
            pushed.clear()


if __name__ == "__main__":
    main()
