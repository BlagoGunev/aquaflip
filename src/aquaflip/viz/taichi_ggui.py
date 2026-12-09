"""Live viewer with Taichi GGUI.

2D: particles drawn as circles on the canvas. 3D: particles in a lit scene with an orbit
camera (hold the right mouse button and drag to look around; W/A/S/D/Q/E to move).
The tank is the unit box, so positions map straight to GGUI's [0, 1] canvas coordinates.
"""

from __future__ import annotations

import numpy as np
import taichi as ti

from aquaflip.config import SimConfig
from aquaflip.state import FluidState

BACKGROUND = (0.07, 0.08, 0.10)
WATER = (0.25, 0.55, 0.95)
TANK = (0.75, 0.75, 0.75)
BODY = (0.95, 0.55, 0.20)  # orange
WATER_ALPHA = 0.03  # see-through 3D water when there's a ball: 0 = invisible, 1 = solid


def _box_edges(dim: int) -> np.ndarray:
    """Line-segment endpoints (pairs of rows) outlining the unit square or cube."""
    corners = np.array(np.meshgrid(*[[0.0, 1.0]] * dim, indexing="ij")).reshape(dim, -1).T
    segments = []
    for i, a in enumerate(corners):
        for b in corners[i + 1 :]:
            if np.sum(a != b) == 1:  # corners differing in one coordinate share an edge
                segments += [a, b]
    return np.asarray(segments, dtype=np.float32)


class TaichiVisualizer:
    def __init__(self, cfg: SimConfig, state: FluidState):
        self.dim = cfg.dim
        self.window = ti.ui.Window(
            f"AquaFLIP {cfg.dim}D", (cfg.window_size, cfg.window_size), vsync=True
        )
        self.canvas = self.window.get_canvas()
        self.canvas.set_background_color(BACKGROUND)

        edges = _box_edges(cfg.dim)
        self.tank_edges = ti.Vector.field(cfg.dim, ti.f32, shape=len(edges))
        self.tank_edges.from_numpy(edges)

        # Rough visual size: the spacing between particles, about dx / ppc^(1/dim).
        spacing = cfg.dx / cfg.ppc ** (1.0 / cfg.dim)
        self.radius = 0.5 * spacing

        if cfg.dim == 3:
            self.scene = self.window.get_scene()
            self.camera = ti.ui.Camera()
            self.camera.position(2.2, 1.4, 2.4)
            self.camera.lookat(0.5, 0.35, 0.5)
            self.camera.up(0.0, 1.0, 0.0)
            self.camera.fov(45)

        # GGUI only draws lists of points, so the ball gets a one-entry list
        self.body_points = None
        if state.body is not None:
            self.body_points = ti.Vector.field(cfg.dim, ti.f32, shape=1)
            # GGUI takes transparency only as a 4th colour number per particle
            self.water_rgba = ti.Vector.field(4, ti.f32, shape=state.num_particles)
            self.water_rgba.fill(ti.Vector([*WATER, WATER_ALPHA]))

    def render(self, state: FluidState, frame: int) -> bool:
        if not self.window.running:
            return False
        if self.body_points is not None:
            self.body_points[0] = state.body.pos[None]  # copy the ball's position in
        if self.dim == 2:
            self.canvas.lines(self.tank_edges, width=0.004, color=TANK)
            self.canvas.circles(state.x, radius=self.radius, color=WATER)
            if self.body_points is not None:
                self.canvas.circles(self.body_points, radius=state.body.radius, color=BODY)
        else:
            self.camera.track_user_inputs(self.window, movement_speed=0.02, hold_key=ti.ui.RMB)
            self.scene.set_camera(self.camera)
            self.scene.ambient_light((0.4, 0.4, 0.4))
            self.scene.point_light(pos=(2.0, 3.0, 2.0), color=(1.0, 1.0, 1.0))
            self.scene.lines(self.tank_edges, width=2.0, color=TANK)
            if self.body_points is not None:
                # ball first, so the see-through water drawn after it lets it show through
                self.scene.particles(self.body_points, radius=state.body.radius, color=BODY)
                self.scene.particles(state.x, radius=self.radius, per_vertex_color=self.water_rgba)
            else:
                self.scene.particles(state.x, radius=self.radius, color=WATER)
            self.canvas.scene(self.scene)
        self.window.show()
        return self.window.running

    def close(self) -> None:
        self.window.destroy()
