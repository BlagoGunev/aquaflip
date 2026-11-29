"""Volume checks: does the water keep its volume?

FLIP particles carry no volume of their own, so "the water shrinks" shows up as particles
bunching together. These helpers measure that from particle positions alone (NumPy, no
Taichi), so they work on live state, on exported frames and in tests.

* ``wet_cells``: cells that contain at least one particle. Times dx^dim this is the
  water volume. Reads a bit high while the water splashes or spreads thin.
* ``particles_per_wet_cell``: the density. Starts at ``cfg.ppc``; grows when the water
  is compressed.
* ``settled_level``: height of the water surface once the water is at rest. A flat,
  evenly filled layer from the floor (y = dx, above the wall cell) to height h has
  mean particle height dx + h / 2, so h = 2 * (mean_y - dx). Compressed water sits lower.
* ``expected_level``: what ``settled_level`` should be if no volume is lost: the initial
  number of filled cells spread evenly over the tank floor.
"""

from __future__ import annotations

import numpy as np

from aquaflip.config import SimConfig


def _cells(positions: np.ndarray, cfg: SimConfig) -> np.ndarray:
    return np.floor(np.asarray(positions) / cfg.dx).astype(np.int64)


def wet_cells(positions: np.ndarray, cfg: SimConfig) -> int:
    """Number of distinct grid cells that contain at least one particle."""
    return len(np.unique(_cells(positions, cfg), axis=0))


def particles_per_wet_cell(positions: np.ndarray, cfg: SimConfig) -> float:
    return len(positions) / wet_cells(positions, cfg)


def settled_level(positions: np.ndarray, cfg: SimConfig) -> float:
    """Water surface height (tank units) of water at rest, from the mean particle height."""
    floor = cfg.dx  # the bottom cell layer is the wall
    return floor + 2.0 * (float(np.mean(np.asarray(positions)[:, 1])) - floor)


def expected_level(initial_positions: np.ndarray, cfg: SimConfig) -> float:
    """Settled water level without volume loss: initial filled cells over the tank floor."""
    floor_cells = (cfg.res - 2) ** (cfg.dim - 1)  # interior columns, walls excluded
    filled = len(initial_positions) / cfg.ppc  # seeded cells (each gets exactly ppc)
    return cfg.dx + filled / floor_cells * cfg.dx
