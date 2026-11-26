import json

import numpy as np
import pytest

from aquaflip.app import App
from aquaflip.config import SimConfig
from aquaflip.scenes import make_scene
from aquaflip.state import FluidState
from aquaflip.viz.blender import to_blender_axes


def headless(dim, **kw):
    return SimConfig(dim=dim, res=16, visualizer="none", frames=3, **kw)


@pytest.mark.parametrize("dim", [2, 3])
def test_scene_inside_tank(dim):
    cfg = headless(dim)
    pos = make_scene(cfg)
    assert pos.ndim == 2 and pos.shape[1] == dim
    assert len(pos) % cfg.ppc == 0
    # the outer cell layer is left free for the walls
    assert pos.min() >= cfg.dx and pos.max() <= 1 - cfg.dx


@pytest.mark.parametrize("dim", [2, 3])
def test_state_shapes(dim):
    cfg = headless(dim)
    state = FluidState(cfg, num_particles=10)
    assert state.x.shape == (10,) and state.x.n == dim
    assert state.pressure.shape == cfg.grid_shape
    assert len(state.vel) == dim
    for d, f in enumerate(state.vel):
        expected = tuple(17 if a == d else 16 for a in range(dim))
        assert f.shape == expected


@pytest.mark.parametrize("dim", [2, 3])
def test_dam_break_column_collapses(dim):
    """After ~0.3 s the upper half of the initial water column should have mostly drained."""
    frames = 30  # 30 frames * 2 substeps * 0.005 s = 0.3 s
    app = App.from_config(SimConfig(dim=dim, res=16, visualizer="none", frames=frames))
    x0 = app.state.positions()
    lo, hi = x0.min(axis=0), x0.max(axis=0)
    mid = 0.5 * (lo[1] + hi[1])

    def upper_half_count(x):
        in_block = np.all((x >= lo) & (x <= hi), axis=1)
        return np.count_nonzero(in_block & (x[:, 1] > mid))

    n0 = upper_half_count(x0)
    assert app.run() == frames
    x = app.state.positions()
    assert np.isfinite(x).all()
    # relative density in the upper half of the initial block (about 0.3 observed at 16^dim)
    assert upper_half_count(x) / n0 < 0.5


def test_npz_export(tmp_path):
    cfg = headless(2, exporter="npz", output_dir=tmp_path)
    app = App.from_config(cfg)
    app.run()
    files = sorted(tmp_path.glob("frame_*.npz"))
    assert len(files) == 4  # initial condition + 3 frames
    data = np.load(files[-1])
    assert data["x"].shape == (app.state.num_particles, 2)
    assert json.loads((tmp_path / "meta.json").read_text())["dim"] == 2


@pytest.mark.parametrize("dim", [2, 3])
def test_blender_writes_ply(dim, tmp_path):
    cfg = SimConfig(dim=dim, res=16, visualizer="blender", frames=3, output_dir=tmp_path)
    app = App.from_config(cfg)
    app.run()

    files = sorted((tmp_path / "blender").glob("frame_*.ply"))
    assert len(files) == 4  # initial condition + 3 frames

    header, body = files[-1].read_bytes().split(b"end_header\n", 1)
    n = app.state.num_particles
    assert f"element vertex {n}\n".encode() in header

    points = np.frombuffer(body, "<f4").reshape(-1, 3)
    sim = app.state.positions()
    np.testing.assert_array_equal(points, to_blender_axes(sim))
    # Blender's up axis (Z) is the sim's up axis (y)
    np.testing.assert_array_equal(points[:, 2], sim[:, 1])
    if dim == 2:
        assert np.all(points[:, 1] == 0)  # 2D lies flat on Y = 0
