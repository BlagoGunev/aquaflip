from __future__ import annotations

from aquaflip.config import SimConfig
from aquaflip.sim.base import Solver
from aquaflip.sim.flip import FlipSolver
from aquaflip.state import FluidState

__all__ = ["FlipSolver", "Solver", "make_solver"]


def make_solver(cfg: SimConfig, state: FluidState) -> Solver:
    if cfg.solver == "flip":
        return FlipSolver(cfg, state)
    raise ValueError(f"unknown solver {cfg.solver!r}")
