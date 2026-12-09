"""Simulation state: particle and MAC-grid Taichi fields, sized by the config's dimension.

Layout (Bridson, staggered MAC grid):
  * cell-centred quantities live on ``grid_shape = (res,) * dim``;
  * the velocity component along axis ``d`` lives on the faces normal to ``d``, so its field
    has one extra sample along that axis: shape ``res + 1`` on axis ``d``, ``res`` elsewhere.

The tank is the unit box [0, 1]^dim; cell ``I`` covers ``[I * dx, (I + 1) * dx)``. Axis 1 is up.
"""

from __future__ import annotations

import numpy as np
import taichi as ti

from aquaflip.config import SimConfig

# cell_type values
AIR = 0
FLUID = 1
SOLID = 2


def face_shape(grid_shape: tuple[int, ...], axis: int) -> tuple[int, ...]:
    return tuple(n + 1 if a == axis else n for a, n in enumerate(grid_shape))


@ti.data_oriented
class FluidState:
    def __init__(self, cfg: SimConfig, num_particles: int):
        if num_particles < 1:
            raise ValueError("the scene produced no particles")
        self.dim = cfg.dim
        self.res = cfg.res
        self.dx = cfg.dx
        self.inv_dx = 1.0 / cfg.dx
        self.grid_shape = cfg.grid_shape
        self.num_particles = num_particles

        # Particles
        self.x = ti.Vector.field(self.dim, ti.f32, shape=num_particles)  # positions
        self.v = ti.Vector.field(self.dim, ti.f32, shape=num_particles)  # velocities

        # MAC grid: one face field per axis for velocity, transfer weights and the pre-force
        # velocity copy used by the FLIP update (v_p += v_new - v_old).
        self.vel = [ti.field(ti.f32, shape=face_shape(self.grid_shape, d)) for d in range(self.dim)]
        self.vel_old = [
            ti.field(ti.f32, shape=face_shape(self.grid_shape, d)) for d in range(self.dim)
        ]
        self.weight = [
            ti.field(ti.f32, shape=face_shape(self.grid_shape, d)) for d in range(self.dim)
        ]

        # Cell-centred
        self.pressure = ti.field(ti.f32, shape=self.grid_shape)
        self.divergence = ti.field(ti.f32, shape=self.grid_shape)
        self.cell_type = ti.field(ti.i32, shape=self.grid_shape)

        # the dropped rigid body, set in App.from_config (None = no body)
        self.body = None

    def set_particles(self, positions: np.ndarray, velocities: np.ndarray | None = None) -> None:
        positions = np.asarray(positions, dtype=np.float32)
        expected = (self.num_particles, self.dim)
        if positions.shape != expected:
            raise ValueError(f"positions must have shape {expected}, got {positions.shape}")
        if velocities is None:
            velocities = np.zeros_like(positions)
        self.x.from_numpy(positions)
        self.v.from_numpy(np.asarray(velocities, dtype=np.float32))

    def positions(self) -> np.ndarray:
        return self.x.to_numpy()

    def velocities(self) -> np.ndarray:
        return self.v.to_numpy()
