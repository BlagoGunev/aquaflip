# The coupling with the water happens in the solver

import math

import numpy as np
import taichi as ti


@ti.data_oriented
class RigidBody:
    def __init__(
        self, dim: int, radius: float, density: float, start, wall: float, restitution: float = 0.5
    ):
        self.dim = dim
        self.radius = radius
        self.wall = wall  # wall thickness (one grid cell)
        self.restitution = restitution  # 1 = full bounce, 0 = no bounce

        # mass = density * volume (in 2D: the circle's area)
        # density 1 = as heavy as water, > 1 sinks, < 1 floats
        if dim == 2:
            volume = math.pi * radius**2  # circle area
        else:
            volume = 4.0 / 3.0 * math.pi * radius**3  # sphere volume
        self.mass = density * volume

        # ball centre (c) and its velocity (v), lecture 8 p.7-9
        # fields so kernels can change them; shape=() = one vector, used as pos[None]
        self.pos = ti.Vector.field(dim, ti.f32, shape=())
        self.vel = ti.Vector.field(dim, ti.f32, shape=())
        self.pos[None] = start

        # force from the water, set by the solver (compute_body_force)
        self.force = ti.Vector.field(dim, ti.f32, shape=())

    @ti.func
    def sdf(self, p):
        # distance from p to the ball's surface: negative = inside, positive = outside
        return (p - self.pos[None]).norm() - self.radius

    def sdf_of_points(self, points: np.ndarray) -> np.ndarray:
        """sdf at every row of ``points`` (N, dim), from Python (App uses it to keep the
        starting water out of the body)."""
        points = np.ascontiguousarray(points, dtype=np.float32)
        out = np.empty(len(points), dtype=np.float32)
        self._sdf_of_points_kernel(points, out)
        return out

    @ti.kernel
    def _sdf_of_points_kernel(self, points: ti.types.ndarray(), out: ti.types.ndarray()):
        for i in range(points.shape[0]):
            p = ti.Vector([points[i, k] for k in ti.static(range(self.dim))], ti.f32)
            out[i] = self.sdf(p)

    @ti.func
    def velocity_at(self, p):
        # how fast the ball moves at point p (with spin later: v + omega x (p - c))
        # no spin yet, so every point moves like the centre
        return self.vel[None]

    def step(self, dt: float, gravity: float):
        self._step_kernel(dt, gravity)

    @ti.kernel
    def _step_kernel(self, dt: float, gravity: float):
        # total force = water + gravity (gravity pulls down along y)
        F = self.force[None]
        F[1] += self.mass * gravity
        # symplectic Euler (lecture 8 p.43): new velocity first, then move with it
        self.vel[None] += dt * F / self.mass
        self.pos[None] += (
            dt * self.vel[None]
        )  # use new velocity already, makes it symplectic instead of explicit

        # bounce off the tank walls, move first, then fix the velocity)
        pos = self.pos[None]
        vel = self.vel[None]
        lo = self.wall + self.radius  # lowest the centre can go: wall + radius
        hi = 1.0 - lo  # same on the other side
        for d in ti.static(range(self.dim)):
            if pos[d] < lo:
                pos[d] = lo
                if vel[d] < 0:  # still moving into the wall
                    vel[d] *= -self.restitution
            elif pos[d] > hi:
                pos[d] = hi
                if vel[d] > 0:
                    vel[d] *= -self.restitution
        self.pos[None] = pos
        self.vel[None] = vel
