"""Initial conditions. Each scene returns particle positions as a NumPy array of shape (N, dim)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from aquaflip.config import SimConfig


def seed_box(cfg: SimConfig, lo: tuple[float, ...], hi: tuple[float, ...]) -> np.ndarray:
    """Fill the grid cells whose centres lie in [lo, hi] with ``cfg.ppc`` jittered particles each.

    Particles are spread over a regular sub-grid inside each cell (k^dim sub-cells, with
    k^dim >= ppc) and jittered within their sub-cell, which avoids clumping.
    """
    dim, dx = cfg.dim, cfg.dx
    rng = np.random.default_rng(cfg.seed)

    lo_cell = np.floor(np.asarray(lo) / dx).astype(int)
    hi_cell = np.ceil(np.asarray(hi) / dx).astype(int)
    lo_cell = np.clip(lo_cell, 1, cfg.res - 1)  # keep the outer cell layer free for walls
    hi_cell = np.clip(hi_cell, 1, cfg.res - 1)
    axes = [np.arange(a, b) for a, b in zip(lo_cell, hi_cell, strict=True)]
    cells = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, dim)

    k = int(np.ceil(cfg.ppc ** (1.0 / dim) - 1e-9))
    sub = np.stack(np.meshgrid(*[np.arange(k)] * dim, indexing="ij"), axis=-1).reshape(-1, dim)
    sub = sub[rng.permutation(len(sub))[: cfg.ppc]]  # pick ppc of the k^dim sub-cells

    offsets = (sub[None, :, :] + rng.random((len(cells), cfg.ppc, dim))) / k
    pos = (cells[:, None, :] + offsets) * dx
    return pos.reshape(-1, dim).astype(np.float32)


def dam_break(cfg: SimConfig) -> np.ndarray:
    """A column of water against the left wall, about to collapse."""
    if cfg.dim == 2:
        return seed_box(cfg, lo=(0.0, 0.0), hi=(0.4, 0.7))
    return seed_box(cfg, lo=(0.0, 0.0, 0.0), hi=(0.4, 0.7, 1.0))


def aquarium(cfg: SimConfig) -> np.ndarray:
    """tank filled evenly with still water up to 70 % of its height (for the filter jet)"""
    hi = (1.0, 0.7, 1.0)[: cfg.dim]
    return seed_box(cfg, lo=(0.0,) * cfg.dim, hi=hi)


SCENES: dict[str, Callable[[SimConfig], np.ndarray]] = {
    "dam_break": dam_break,
    "aquarium": aquarium,
}


def make_scene(cfg: SimConfig) -> np.ndarray:
    return SCENES[cfg.scene](cfg)
