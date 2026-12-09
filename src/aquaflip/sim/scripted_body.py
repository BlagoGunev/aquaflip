"""A body that follows a fixed path instead of physics, for testing one-way coupling (part B).

Forces and gravity are ignored, so the water can't change the body's motion: whatever happens
to the water comes from the body pushing it. Same interface as RigidBody (sdf, velocity_at,
step), so the solver can't tell the difference.

A path is a function t -> (position, velocity). Its velocity must be the derivative of its
position: the faces next to the body get that velocity, and if it didn't match how the body
really moves, the water would be pushed at the wrong speed.
"""

import math
from collections.abc import Callable, Sequence

import taichi as ti

from aquaflip.sim.rigid_body import RigidBody

Path = Callable[[float], tuple[list[float], list[float]]]


@ti.data_oriented
class ScriptedBody(RigidBody):
    def __init__(self, dim: int, radius: float, path: Path, wall: float):
        pos, vel = path(0.0)
        super().__init__(dim, radius, density=1.0, start=pos, wall=wall)
        self.vel[None] = vel
        self.path = path
        self.time = 0.0

    def step(self, dt: float, gravity: float):
        # gravity is ignored on purpose: the path decides where the body is
        self.time += dt
        pos, vel = self.path(self.time)
        self.pos[None] = pos
        self.vel[None] = vel


def sway(centre: Sequence[float], amplitude: float, period: float) -> Path:
    """Back and forth along x around ``centre``: x(t) = cx + amplitude * sin(2 pi t / period)."""
    omega = 2.0 * math.pi / period

    def path(t: float):
        pos, vel = list(centre), [0.0] * len(centre)
        pos[0] += amplitude * math.sin(omega * t)
        vel[0] = amplitude * omega * math.cos(omega * t)
        return pos, vel

    return path


def plunge(centre: Sequence[float], depth: float, period: float) -> Path:
    """Up and down along y, starting at ``centre`` (above the water) and going ``depth`` down
    at the bottom of the swing: y(t) = cy - depth * (1 - cos(2 pi t / period)) / 2."""
    omega = 2.0 * math.pi / period

    def path(t: float):
        pos, vel = list(centre), [0.0] * len(centre)
        pos[1] -= 0.5 * depth * (1.0 - math.cos(omega * t))
        vel[1] = -0.5 * depth * omega * math.sin(omega * t)
        return pos, vel

    return path
