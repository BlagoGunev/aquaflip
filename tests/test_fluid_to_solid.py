"""Two-way coupling: the water pushes the ball back (pressure force, smoothing, dt limit).

Ball only (no cube, no torque). Aquarium scene: still water up to y = 0.7, jet off.

Compare buoyancy against the *voxelized* volume (body cells * dx^dim), not 4/3 pi r^3: the
pressure only acts on the staircase of body cells, which differs a lot at low res.
"""

import numpy as np
import pytest

from aquaflip import diagnostics as dg
from aquaflip.app import App
from aquaflip.config import SimConfig
from aquaflip.sim.rigid_body import RigidBody
from aquaflip.sim.scripted_body import ScriptedBody
from aquaflip.state import SOLID

RADIUS = 0.08
SURFACE = 0.7  # water level of the aquarium scene
RES = {2: 64, 3: 32}  # ball radius 5.1 and 2.6 cells


def make_cfg(dim, **kw):
    return SimConfig(dim=dim, res=RES[dim], scene="aquarium", visualizer="none", frames=1, **kw)


def held_still(centre):
    """Path for a ScriptedBody that stays at ``centre`` (holds the ball in place)."""

    def path(t):
        return list(centre), [0.0] * len(centre)

    return path


def voxel_volume(app) -> float:
    """Volume of the body as the grid sees it: number of body cells * dx^dim."""
    cfg = app.cfg
    body = app.state.cell_type.to_numpy() == SOLID
    walls = np.ones_like(body)
    walls[(slice(1, cfg.res - 1),) * cfg.dim] = False  # interior = not the wall layer
    return np.count_nonzero(body & ~walls) * cfg.dx**cfg.dim


def hold_ball(dim, height, seconds, record_from, **cfg_kw):
    """Hold a ball still at ``height`` (centred in x and z) and step the water.
    Returns the app and body.force at every step from ``record_from`` seconds on."""
    cfg = make_cfg(dim, **cfg_kw)
    centre = [0.5] * dim
    centre[1] = height
    body = ScriptedBody(dim, RADIUS, held_still(centre), wall=cfg.dx)
    app = App.from_config(cfg, body=body)
    forces = []
    for i in range(round(seconds / cfg.dt)):
        app.solver.step(app.state, cfg.dt)
        if (i + 1) * cfg.dt > record_from:
            forces.append(body.force[None].to_numpy())
    return app, np.array(forces)


@pytest.mark.parametrize("dim", [2, 3])
def test_no_force_in_air(dim):
    """Ball above the water: no FLUID neighbours, so the pressure force is exactly 0."""
    height = SURFACE + RADIUS + 0.1  # bottom of the ball 0.1 above the surface
    _, forces = hold_ball(dim, height, seconds=0.05, record_from=0.0)
    assert np.all(forces == 0.0)


@pytest.mark.parametrize("dim", [2, 3])
def test_buoyancy_of_held_ball(dim):
    """Ball held still, fully under settled water: force ~ -gravity * voxel_volume, pointing
    up, sideways components ~ 0 (Archimedes)."""
    # measured over 0.5-1 s: 2D 0.968, 3D 0.999 of the expected force (without extrapolating
    # the face pressure it was ~1.11 and 1.25: one cell too tall per column). 8 %: in 2D the
    # water still sloshes, so half a second doesn't average the force out completely
    app, forces = hold_ball(dim, height=0.35, seconds=1.0, record_from=0.5)
    expected = -app.cfg.gravity * voxel_volume(app)
    mean = forces.mean(axis=0)
    assert mean[1] == pytest.approx(expected, rel=0.08)
    sideways = np.delete(mean, 1)
    assert np.abs(sideways).max() < 0.02 * expected


def test_force_smoothing_reduces_noise():
    """Held ball: step-to-step spread of body.force is smaller with body_force_smoothing > 0
    than with 0, and the mean is about the same.

    2D only: in 3D at res 32 the held ball's force is already constant (no noise to remove).
    """
    runs = {}
    for s in (0.0, 0.9):
        _, forces = hold_ball(2, 0.35, seconds=1.0, record_from=0.5, body_force_smoothing=s)
        fy = forces[:, 1]
        runs[s] = (fy.mean(), np.abs(np.diff(fy)).mean())
    (mean_raw, jitter_raw), (mean_smooth, jitter_smooth) = runs[0.0], runs[0.9]
    assert mean_smooth == pytest.approx(mean_raw, rel=0.05)
    # measured: about half the step-to-step change with s = 0.9
    assert jitter_smooth < 0.75 * jitter_raw


@pytest.mark.parametrize("dim", [2, 3])
def test_split_step_limits_body_motion(dim):
    """Fast ball: App.split_step returns equal steps summing to dt, each short enough that
    |vel| * step <= body_max_cells_per_step * dx. Ball at rest or no body: [dt]."""
    cfg = make_cfg(dim)
    start = [0.5] * dim
    start[1] = 0.9
    ball = RigidBody(dim, RADIUS, 2.0, start, cfg.dx)
    app = App.from_config(cfg, body=ball)

    # at rest: one step
    assert app.split_step(cfg.dt) == [cfg.dt]

    # 10 m/s: 0.05 per step of 0.005, more than one cell (1/64 or 1/32)
    vel = [0.0] * dim
    vel[1] = -10.0
    ball.vel[None] = vel
    steps = app.split_step(cfg.dt)
    assert len(steps) > 1
    assert sum(steps) == pytest.approx(cfg.dt)
    assert max(steps) == pytest.approx(min(steps))
    assert 10.0 * max(steps) <= cfg.body_max_cells_per_step * cfg.dx * (1 + 1e-6)

    # no body: one step
    plain = App.from_config(make_cfg(dim))
    assert plain.split_step(cfg.dt) == [cfg.dt]


@pytest.fixture(scope="module", params=[2, 3], ids=["2d", "3d"])
def drop(request):
    """Drop a ball of density 2 from just above the water and let it settle on the floor.
    Shared by the two drop tests (the run is the slow part). Records t, y, vy every step."""
    dim = request.param
    cfg = make_cfg(dim)
    start = [0.5] * dim
    start[1] = 0.8  # bottom of the ball 0.02 above the surface
    ball = RigidBody(dim, RADIUS, 2.0, start, cfg.dx)
    app = App.from_config(cfg, body=ball)
    track = []
    for i in range(round(1.5 / cfg.dt)):
        app.solver.step(app.state, cfg.dt)
        track.append(((i + 1) * cfg.dt, ball.pos[None][1], ball.vel[None][1]))
    return app, ball, np.array(track)


def test_heavy_ball_slows_down_in_water(drop):
    """Free drop (density 2): sinks slower than free fall once under water, and the sinking
    speed levels off (terminal velocity) before the floor."""
    app, ball, track = drop
    t, y, vy = track.T
    g = -app.cfg.gravity
    # fully under water (top of the ball 0.08 below the surface), not yet near the floor
    under = (y + RADIUS < SURFACE - 0.08) & (y > 0.25)
    assert under.sum() > 20
    t, vy = t[under], vy[under]
    accel = -(vy[-1] - vy[0]) / (t[-1] - t[0])  # mean downward acceleration
    # buoyancy alone would leave g * (1 - 1/density) = g / 2: the water's drag must take
    # most of that away. Measured: 2D 0.7, 3D 1.0 m/s^2 against 4.9.
    assert accel < 0.5 * (g / 2)
    # and the ball sinks clearly slower than in free fall from its start
    assert np.abs(vy).max() < 0.75 * np.sqrt(2 * g * (0.8 - 0.25))


def test_heavy_ball_rests_on_floor(drop):
    """Free drop: after a few seconds the ball lies on the floor, no jitter, no NaN, and the
    water volume stays within tolerance (diagnostics)."""
    app, ball, track = drop
    cfg = app.cfg
    t, y, vy = track.T
    floor = cfg.dx + RADIUS  # wall layer + radius
    last = t > 1.0  # it reaches the floor at about t = 0.65 s
    assert y[last] == pytest.approx(floor, abs=1e-4)  # lying still, not bouncing
    # the floor bounce leaves a small upward velocity every step (restitution * the step's
    # gravity + water force), the position doesn't move
    assert np.abs(vy[last]).max() < 0.1
    x = app.state.positions()
    assert np.isfinite(x).all()
    assert dg.particles_per_wet_cell(x, cfg) == pytest.approx(cfg.ppc, rel=0.05)
