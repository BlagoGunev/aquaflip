"""One-way coupling: the body pushes the water (ScriptedBody, so the water can't push back).

Three pieces, each tested on its own, then the milestone: a ball on a scripted path through
still water keeps the volume.

Milestone numbers at res 32 after 4 s (see docs/solid_to_fluid.md, scripts/measure_coupling.py):
  particles pushed out per step: full coupling ~1, body faces at 0 like a wall 10-54
  particles per wet cell:        full coupling 3.90 (sway), 3.91 (plunge), target 4
"""

import numpy as np
import pytest

from aquaflip import diagnostics as dg
from aquaflip.app import App
from aquaflip.config import SimConfig
from aquaflip.sim.flip import FlipSolver
from aquaflip.sim.scripted_body import ScriptedBody, plunge, sway
from aquaflip.state import SOLID, FluidState

RADIUS = 0.15


def constant_velocity(dim, vel):
    """Starts in the middle of the tank and moves at ``vel``."""

    def path(t):
        return [0.5 + t * v for v in vel], list(vel)

    return path


def body_mask(cell_type, res):
    """SOLID cells that are not the tank walls."""
    body = cell_type == SOLID
    walls = np.ones_like(body)
    walls[(slice(1, res - 1),) * cell_type.ndim] = False
    return body & ~walls


@pytest.mark.parametrize("dim", [2, 3])
def test_body_cells_are_solid(dim):
    """mark_cells: exactly the cells whose centre is inside the body become SOLID."""
    cfg = SimConfig(dim=dim, res=16, scene="aquarium", visualizer="none", frames=1)
    body = ScriptedBody(dim, RADIUS, constant_velocity(dim, [0.0] * dim), wall=cfg.dx)
    app = App.from_config(cfg, body=body)
    app.solver.mark_cells(app.state)

    cell_type = app.state.cell_type.to_numpy()
    centres = (np.indices(cfg.grid_shape).reshape(dim, -1).T + 0.5) * cfg.dx
    inside = (body.sdf_of_points(centres) < 0).reshape(cfg.grid_shape)
    np.testing.assert_array_equal(body_mask(cell_type, cfg.res), inside)
    assert inside.any()


@pytest.mark.parametrize("dim", [2, 3])
def test_body_faces_move_with_body(dim):
    """enforce_boundaries: faces between the body and water/air carry the body's velocity
    (normal component), the tank's outer faces stay 0."""
    vel = [0.3, -0.2, 0.1][:dim]
    cfg = SimConfig(dim=dim, res=16, scene="aquarium", visualizer="none", frames=1)
    body = ScriptedBody(dim, RADIUS, constant_velocity(dim, vel), wall=cfg.dx)
    app = App.from_config(cfg, body=body)
    app.solver.mark_cells(app.state)
    app.solver.enforce_boundaries(app.state)

    cell_type = app.state.cell_type.to_numpy()
    body_cells = body_mask(cell_type, cfg.res)
    solid = cell_type == SOLID
    for d in range(dim):
        face_vel = np.moveaxis(app.state.vel[d].to_numpy(), d, 0)
        b, s = np.moveaxis(body_cells, d, 0), np.moveaxis(solid, d, 0)
        # inner faces 1..res-1 sit between cell i-1 (prev) and cell i (next)
        b_prev, b_next, s_prev, s_next = b[:-1], b[1:], s[:-1], s[1:]
        body_face = (b_prev & ~s_next) | (b_next & ~s_prev)
        assert body_face.any()
        np.testing.assert_allclose(face_vel[1:-1][body_face], vel[d], rtol=1e-6)
        np.testing.assert_array_equal(face_vel[[0, -1]], 0.0)


@pytest.mark.parametrize("dim", [2, 3])
def test_particles_pushed_out_of_body(dim):
    """push_particles_out_of_body: particles inside end up just outside the surface, inside
    the tank, and particles already outside don't move."""
    cfg = SimConfig(dim=dim, res=16, visualizer="none", frames=1)
    rng = np.random.default_rng(0)
    # half inside the ball (even the exact centre), half well outside it
    inside = 0.5 + rng.uniform(-1, 1, (200, dim)) * RADIUS / np.sqrt(dim)
    inside[0] = 0.5
    outside = 0.5 + rng.choice([-1, 1], (200, dim)) * rng.uniform(1.5, 2.5, (200, dim)) * RADIUS
    x0 = np.concatenate([inside, outside]).astype(np.float32)

    state = FluidState(cfg, num_particles=len(x0))
    state.set_particles(x0)
    state.body = ScriptedBody(dim, RADIUS, constant_velocity(dim, [0.0] * dim), wall=cfg.dx)
    solver = FlipSolver(cfg, state)
    assert (state.body.sdf_of_points(x0[:200]) < 0).all()
    solver.push_particles_out_of_body(state)

    x = state.positions()
    phi = state.body.sdf_of_points(x)
    assert phi.min() > 0
    np.testing.assert_allclose(phi[:200], solver.push_margin, atol=1e-5)  # on the surface
    np.testing.assert_array_equal(x[200:], x0[200:])
    assert x.min() >= cfg.dx and x.max() <= 1 - cfg.dx


def test_no_water_starts_inside_body():
    """A body placed in the water takes up its volume: the particles there are left out."""
    base = dict(dim=2, res=32, scene="aquarium", visualizer="none", frames=1)
    n_water = App.from_config(SimConfig(**base)).state.num_particles
    app = App.from_config(SimConfig(**base, body="sphere", body_size=RADIUS, body_height=0.35))
    x = app.state.positions()
    assert app.state.body.sdf_of_points(x).min() > 0
    cfg = app.cfg
    removed = (n_water - len(x)) / cfg.ppc * cfg.dx**2  # in tank area
    assert removed == pytest.approx(np.pi * RADIUS**2, rel=0.1)


@pytest.mark.parametrize("path", ["sway", "plunge"])
def test_scripted_ball_keeps_volume(path):
    """Milestone: a ball on a scripted path through still water. sway: back and forth under
    the surface. plunge: in through the surface and out again.

    * The grid keeps the water out of the body by itself: the push-out (safety net) moves
      ~1 particle per step. With the body's faces at 0 (a wall that doesn't move) it is
      10-54, and the water gets squeezed.
    * The volume stays: particles per wet cell within 5 % of 4 (as test_jet_keeps_volume).
    * The body really pushes the water: still water stays below 0.001 m/s."""
    cfg = SimConfig(dim=2, res=32, scene="aquarium", visualizer="none", frames=1)
    centre = [0.5, 0.35] if path == "sway" else [0.5, 0.85]
    motion = sway(centre, 0.25, 2.0) if path == "sway" else plunge(centre, 0.5, 3.0)
    body = ScriptedBody(2, 0.08, motion, wall=cfg.dx)
    app = App.from_config(cfg, body=body)

    pushed = []
    push = app.solver.push_particles_out_of_body

    def counting_push(state):
        pushed.append(np.count_nonzero(body.sdf_of_points(state.positions()) < 0))
        push(state)

    app.solver.push_particles_out_of_body = counting_push
    for _ in range(round(4.0 / (cfg.dt * cfg.substeps))):
        app.step_frame()

    x, v = app.state.positions(), app.state.velocities()
    assert np.isfinite(x).all()
    assert body.sdf_of_points(x).min() > 0
    assert np.mean(pushed) < 5
    assert dg.particles_per_wet_cell(x, cfg) == pytest.approx(cfg.ppc, rel=0.05)
    assert np.linalg.norm(v, axis=1).mean() > 0.02
