from __future__ import annotations

from typing import Protocol

from aquaflip.state import FluidState


class Solver(Protocol):
    """Advances the fluid state by one time step, in place (Taichi fields are mutated)."""

    def step(self, state: FluidState, dt: float) -> None: ...
