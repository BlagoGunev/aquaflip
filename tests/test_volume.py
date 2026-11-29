"""The water must keep its volume, and still water must stay still.

Before the fixes (particles moved with their FLIP velocity, no density correction) the
filter jet squeezed the water in the aquarium to ~9 particles per cell instead of 4 within
10 s, and dam_break settled at ~2/3 of its height. See ``aquaflip.diagnostics``.

Values at res 32 after 5 s, for reference:
  jet, particles per cell:  original 4.69, grid advection only 4.37, both fixes 3.93
  dam_break level / target: original 0.84, grid advection only 0.94, both fixes 1.03
"""

import numpy as np
import pytest

from aquaflip import diagnostics as dg
from aquaflip.app import App
from aquaflip.config import SimConfig


def run(seconds: float, res: int = 32, **kw) -> tuple[SimConfig, App, np.ndarray]:
    cfg = SimConfig(dim=2, res=res, visualizer="none", frames=1, **kw)
    app = App.from_config(cfg)
    x0 = app.state.positions()
    for _ in range(round(seconds / (cfg.dt * cfg.substeps))):
        app.step_frame()
    return cfg, app, x0


def test_jet_keeps_volume():
    """The jet keeps the water moving, so any bunching up shows as more particles per cell.
    Needs both fixes: with grid advection alone it is ~9 % too dense after 5 s."""
    cfg, app, _ = run(5.0, scene="aquarium", jet_accel=5.0)
    ppc = dg.particles_per_wet_cell(app.state.positions(), cfg)
    assert ppc == pytest.approx(cfg.ppc, rel=0.05)


def test_dam_break_settles_at_expected_level():
    cfg, app, x0 = run(5.0, scene="dam_break")
    level = dg.settled_level(app.state.positions(), cfg)
    assert level == pytest.approx(dg.expected_level(x0, cfg), rel=0.1)


def test_still_water_stays_still():
    """The density correction must not stir up water at rest. It does if it is too strong
    (density_strength 0.05 at res 64: mean speed ~0.2 m/s), so this runs at res 64."""
    _, app, _ = run(2.0, res=64, scene="aquarium")
    speed = np.linalg.norm(app.state.velocities(), axis=1)
    assert speed.mean() < 0.01
