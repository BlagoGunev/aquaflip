"""Hybrid FLIP/PIC solver on a staggered MAC grid.

One step, in the order from the project plan (Zhu & Bridson 2005; Centeno & Pereira 2024):

    clear_grid
    particles_to_grid        P2G: splat particle velocities onto face velocities
    save_grid_velocities     keep a copy for the FLIP delta
    apply_forces             gravity (later: filter jet)
    mark_cells               fluid / air / solid classification
    enforce_boundaries       zero normal velocity at solid faces
    compute_divergence
    solve_pressure           e.g. ti.linalg.MatrixFreeCG or MGPCG
    apply_pressure_gradient  make the face velocities divergence-free
    grid_to_particles        G2P: v_p = flip_ratio * FLIP + (1 - flip_ratio) * PIC
    advect_particles         move particles through the grid velocity field

Each stage is its own method so it can be developed and tested on its own. Stages that are
not implemented yet are no-ops, so for now ``step`` leaves the particles unchanged.

All kernels are dimension-generic: loop with ``ti.grouped`` and ``ti.static(range(dim))``,
never write separate 2D and 3D versions.
"""

from __future__ import annotations

import taichi as ti

from aquaflip.config import SimConfig
from aquaflip.state import FluidState


@ti.data_oriented
class FlipSolver:
    def __init__(self, cfg: SimConfig, state: FluidState):
        self.cfg = cfg
        self.dim = cfg.dim
        self.flip_ratio = cfg.flip_ratio
        self.gravity = cfg.gravity
        self.state = state

    def step(self, state: FluidState, dt: float) -> None:
        self.clear_grid(state)
        self.particles_to_grid(state)
        self.save_grid_velocities(state)
        self.apply_forces(state, dt)
        self.mark_cells(state)
        self.enforce_boundaries(state)
        self.compute_divergence(state)
        self.solve_pressure(state, dt)
        self.apply_pressure_gradient(state, dt)
        self.grid_to_particles(state)
        self.advect_particles(state, dt)

    # --- Grid reset ---------------------------------------------------------------------

    def clear_grid(self, state: FluidState) -> None:
        """Zero face velocities and transfer weights before P2G."""
        self._clear_grid_kernel()

    @ti.kernel
    def _clear_grid_kernel(self):
        for d in ti.static(range(self.dim)):
            for I in ti.grouped(self.state.vel[d]):
                self.state.vel[d][I] = 0.0
                self.state.weight[d][I] = 0.0

    # --- Transfers ----------------------------------------------------------------------

    def particles_to_grid(self, state: FluidState) -> None:
        """P2G: for each axis d, splat v_p[d] with (bi)linear weights onto the faces normal to
        d, accumulating into ``vel[d]`` and ``weight[d]``, then divide by the weights."""

    def save_grid_velocities(self, state: FluidState) -> None:
        """Copy ``vel`` into ``vel_old`` so G2P can form the FLIP delta (vel - vel_old)."""

    def grid_to_particles(self, state: FluidState) -> None:
        """G2P: interpolate the new face velocities to the particles and blend
        v_p = flip_ratio * (v_p + interp(vel - vel_old)) + (1 - flip_ratio) * interp(vel)."""

    # --- Forces and boundaries ----------------------------------------------------------

    def apply_forces(self, state: FluidState, dt: float) -> None:
        """Add gravity (dt * g) to the vertical face velocities. The filter jet goes here later."""

    def mark_cells(self, state: FluidState) -> None:
        """Set ``cell_type``: SOLID for tank walls and obstacles, FLUID for cells containing
        particles, AIR otherwise."""

    def enforce_boundaries(self, state: FluidState) -> None:
        """Zero the normal velocity on faces adjacent to SOLID cells (free-slip walls)."""

    # --- Pressure projection ------------------------------------------------------------

    def compute_divergence(self, state: FluidState) -> None:
        """divergence[I] = sum_d (vel[d][I + e_d] - vel[d][I]) / dx for FLUID cells."""

    def solve_pressure(self, state: FluidState, dt: float) -> None:
        """Solve the Poisson equation for ``pressure`` on FLUID cells (AIR: p = 0,
        SOLID: Neumann), e.g. with ti.linalg.MatrixFreeCG."""

    def apply_pressure_gradient(self, state: FluidState, dt: float) -> None:
        """Subtract dt * grad(p) from face velocities between non-solid cells."""

    # --- Particles ----------------------------------------------------------------------

    def advect_particles(self, state: FluidState, dt: float) -> None:
        """Move particles through the grid velocity (RK2), then push them out of solids."""
