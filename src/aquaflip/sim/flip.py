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

# from __future__ import annotations

import taichi as ti

from aquaflip.config import SimConfig
from aquaflip.state import AIR, FLUID, SOLID, FluidState


@ti.data_oriented
class FlipSolver:
    def __init__(self, cfg: SimConfig, state: FluidState):
        self.cfg = cfg
        self.dim = cfg.dim
        self.flip_ratio = cfg.flip_ratio
        self.gravity = cfg.gravity
        self.state = state
        # Jacobi writes new guesses here, so neighbours still read the old ones
        self.pressure_new = ti.field(ti.f32, shape=state.grid_shape)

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

    @ti.func
    def is_solid(self, I):
        # a cell is wall if its on the edge of the tank on any axis
        solid = False
        for d in ti.static(range(self.dim)):  # default dim is 2/3
            if I[d] == 0 or I[d] == self.state.res - 1:
                solid = True
        return solid

    def mark_cells(self, state: FluidState) -> None:
        """Set ``cell_type``: SOLID for tank walls and obstacles, FLUID for cells containing
        particles, AIR otherwise."""
        # step() calls this, the kernel does the work
        self._mark_cells_kernel()

    # kernels cant take state as argument, so we use self.state
    @ti.kernel
    def _mark_cells_kernel(self):
        # label every cell as wall or air
        for cell in ti.grouped(self.state.cell_type):
            if self.is_solid(cell):
                self.state.cell_type[cell] = SOLID
            else:
                self.state.cell_type[cell] = AIR

        # cells with a particle in them are water
        for p in self.state.x:
            pos = self.state.x[p]
            # from tank units to cell units, flooring and 32bit integer transfrom
            cell = ti.cast(ti.floor(pos * self.state.inv_dx), ti.i32)
            if self.state.cell_type[cell] != SOLID:
                self.state.cell_type[cell] = FLUID

    def enforce_boundaries(self, state: FluidState) -> None:
        """Zero the normal velocity on faces adjacent to SOLID cells (free-slip walls)."""
        self._enforce_boundaries_kernel()

    @ti.kernel
    def _enforce_boundaries_kernel(self):  # only for walls (and maybe rocks or whatever)
        for d in ti.static(range(self.dim)):
            for side in ti.grouped(self.state.vel[d]):
                # the two cells this side sits between
                prev_cell = side - ti.Vector.unit(self.dim, d, ti.i32)
                next_cell = side

                if side[d] == 0 or side[d] == self.state.res:
                    # side on the outer edge of the grid
                    self.state.vel[d][side] = 0.0
                elif (
                    self.state.cell_type[prev_cell] == SOLID
                    or self.state.cell_type[next_cell] == SOLID
                ):
                    # side touches a wall
                    self.state.vel[d][side] = 0.0

    # --- Pressure projection ------------------------------------------------------------

    def compute_divergence(self, state: FluidState) -> None:
        """divergence[I] = sum_d (vel[d][I + e_d] - vel[d][I]) / dx for FLUID cells."""
        self._compute_divergence_kernel()

    @ti.kernel
    def _compute_divergence_kernel(self):
        for cell in ti.grouped(self.state.divergence):
            div = 0.0
            if self.state.cell_type[cell] == FLUID:
                for d in ti.static(range(self.dim)):
                    # the two sides of this cell along axis d (d=3 in 3d :) 0,1,2 )
                    prev_side = cell
                    next_side = cell + ti.Vector.unit(self.dim, d, ti.i32)
                    # flow out minus flow in
                    div += self.state.vel[d][next_side] - self.state.vel[d][prev_side]
                # divide by dx (inv_dx = 1/dx) to get velocity change per unit length(cell size)
                div *= self.state.inv_dx
                # pressure solver needs to make this val into 0
            self.state.divergence[cell] = div

    def solve_pressure(self, state: FluidState, dt: float) -> None:
        """Solve the Poisson equation for ``pressure`` on FLUID cells (AIR: p = 0,
        SOLID: Neumann)"""
        # Jacobi: repeat, every round guesses get better
        for _ in range(100):
            self._jacobi_kernel(dt)  # compute new guesses into pressure_new
            self._copy_pressure_kernel()  # new guesses become the current ones

    @ti.kernel
    def _copy_pressure_kernel(self):
        for cell in ti.grouped(self.state.pressure):
            self.state.pressure[cell] = self.pressure_new[cell]

    @ti.kernel
    def _jacobi_kernel(self, dt: float):
        # Poisson eq (from slide 40) must hold in every water cell: one equation per cell
        for cell in ti.grouped(self.state.pressure):
            if self.state.cell_type[cell] == FLUID:  # air has p = 0, walls have no water
                # this is right side of poisson equation (nabla · U_old) = div(U_old))
                div = self.state.divergence[cell]

                # Laplacian: one 2nd derivative per axis, summed (slide 41)
                # since grid, no smooth function we must approximate:
                # use finite diff approx for 2nd deriv. from slide 41:
                # (p_next - 2*p_curr + p_prev) /dx^2
                # collect only neighbours, p_curr is unknown
                neighbour_sum = 0.0
                num_neighbours = 0
                for d in ti.static(range(self.dim)):
                    step = ti.Vector.unit(self.dim, d, ti.i32)
                    next_cell = cell + step
                    prev_cell = cell - step

                    # boundary conditions
                    if self.state.cell_type[next_cell] != SOLID:
                        num_neighbours += 1
                    if self.state.cell_type[prev_cell] != SOLID:
                        num_neighbours += 1

                    # only water adds its pressure, air has p = 0
                    if self.state.cell_type[next_cell] == FLUID:
                        neighbour_sum += self.state.pressure[next_cell]  # p_next
                    if self.state.cell_type[prev_cell] == FLUID:
                        neighbour_sum += self.state.pressure[prev_cell]  # p_prev
                # but p_curr still missing

                # dt/dx² · (4·p_ij − p_{i+1,j} − p_{i-1,j} − p_{i,j+1} − p_{i,j-1}) = −(1/dx)·((u..) + (v..))
                #           \/       \                                            /    \                    /
                # num_neig · p_curr             neighbour_sum                               divergence

                # this leads to: dt/dx² · (num_neighbours · p_curr − neighbour_sum) = −div

                # num_neighbours · p_curr − neighbour_sum = −div · dx² / dt       (× dx²/dt)
                # num_neighbours · p_curr = neighbour_sum − div · dx² / dt        (+ neighbour_sum)
                # p_curr = (neighbour_sum − div · dx² / dt) / num_neighbours      (÷ num_neighbours)

                # hand crafted comments btw:)

                new_p = (neighbour_sum - div * self.state.dx**2 / dt) / num_neighbours
                self.pressure_new[cell] = new_p
            else:  # not fluid
                self.pressure_new[cell] = 0  # boundary conditions on slide 29

    def apply_pressure_gradient(self, state: FluidState, dt: float) -> None:
        """Subtract dt * grad(p) from face velocities between non-solid cells."""
        self._apply_pressure_gradient(dt)

    @ti.kernel
    def _apply_pressure_gradient(self, dt: float):
        # u_new = u_old - dt * nabla p (slide 40), on every side
        # explicit euler but stable:
        # p is chosen for the result (div = 0), so the push cant overshoot
        for d in ti.static(range(self.dim)):
            for side in ti.grouped(self.state.vel[d]):
                if side[d] > 0 and side[d] < self.state.res:  # skip first & last
                    prev_cell = side - ti.Vector.unit(self.dim, d, ti.i32)
                    next_cell = side
                    prev_type = self.state.cell_type[prev_cell]
                    next_type = self.state.cell_type[next_cell]

                    if prev_type != SOLID and next_type != SOLID:
                        if prev_type == FLUID or next_type == FLUID:  # water-water water-air
                            gradient_p = (
                                self.state.pressure[next_cell] - self.state.pressure[prev_cell]
                            ) / self.state.dx
                            # u_new = u_old - dt * nabla p
                            self.state.vel[d][side] -= dt * gradient_p

    # --- Particles ----------------------------------------------------------------------

    def advect_particles(self, state: FluidState, dt: float) -> None:
        """Move particles through the grid velocity (RK2), then push them out of solids."""
