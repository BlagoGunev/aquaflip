"""Hybrid FLIP/PIC solver on a staggered MAC grid.

One step, in the order from the project plan (Zhu & Bridson 2005; Centeno & Pereira 2024):

    clear_grid
    particles_to_grid        P2G: splat particle velocities onto face velocities
    save_grid_velocities     keep a copy for the FLIP delta
    apply_forces             gravity (later: filter jet)
    mark_cells               fluid / air / solid (tank walls and the body) classification
    enforce_boundaries       normal velocity at solid faces: 0 at walls, the body's at the body
    compute_divergence       + density correction (pushes over-full cells apart)
    solve_pressure           e.g. ti.linalg.MatrixFreeCG or MGPCG
    apply_pressure_gradient  make the face velocities divergence-free
    compute_body_force       (with a body) pressure on the body's faces -> body.force
    grid_to_particles       G2P: v_p = flip_ratio * FLIP + (1 - flip_ratio) * PIC
    advect_particles         move particles through the grid velocity field (RK2)
    body.step                (with a body) move the body
    push_particles_out_of_body  (with a body) water the body moved into goes to its surface

Each stage is its own method so it can be developed and tested on its own. Stages that are
not implemented yet are no-ops, so for now ``step`` leaves the particles unchanged.

All kernels are dimension-generic: loop with ``ti.grouped`` and ``ti.static(range(dim))``,
never write separate 2D and 3D versions.
"""

# from __future__ import annotations

import math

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
        # filter jet settings, see SimConfig
        self.jet_accel = cfg.jet_accel
        self.jet_max_speed = cfg.jet_max_speed
        self.jet_height = cfg.jet_height
        self.jet_radius = cfg.jet_radius
        self.jet_length = cfg.jet_length
        # density correction, see compute_divergence
        self.density_strength = cfg.density_strength
        self.ppc = float(cfg.ppc)  # particles per cell at the start = the "right" density

        self.state = state
        # Is there a rigid body? Fixed here, like dim: kernels use it in ti.static, so without
        # a body its code isn't even compiled and the kernels are the same as before.
        self.has_body = state.body is not None
        # how far outside the body's surface pushed-out particles are put (see
        # push_particles_out_of_body): a hair's width, so the next step doesn't push them again
        self.push_margin = 0.01 * cfg.dx
        # see compute_body_force and max_body_dt
        self.body_force_smoothing = cfg.body_force_smoothing
        self.body_max_cells_per_step = cfg.body_max_cells_per_step
        # cells per axis of the box _pressure_force_kernel searches for body cells: the ball's
        # diameter in cells, +1 because a diameter can touch one more cell than it covers,
        # +2 for a cell of margin on each side (float rounding at the ball's edge)
        self.body_box = 1
        if self.has_body:
            self.body_box = math.ceil(2.0 * state.body.radius * state.inv_dx) + 3
        # last step's (smoothed) force on the body, kept by _pressure_force_kernel before it
        # resets body.force; smooth_body_force mixes it with the new one
        self.body_force_old = ti.Vector.field(self.dim, ti.f32, shape=())
        # Jacobi writes new guesses here, so neighbours still read the old ones
        self.pressure_new = ti.field(ti.f32, shape=state.grid_shape)
        # particles in each cell, for the density correction
        self.particle_count = ti.field(ti.f32, shape=state.grid_shape)

    def step(self, state: FluidState, dt: float) -> None:
        self.clear_grid(state)
        self.particles_to_grid(state)
        self.save_grid_velocities(state)
        self.apply_forces(state, dt)
        self.mark_cells(state)
        self.enforce_boundaries(state)
        self.compute_divergence(state, dt)
        self.solve_pressure(state, dt)
        self.apply_pressure_gradient(state, dt)
        if self.has_body:
            # the water pushes back: reads the pressure that was just solved, before
            # body.step uses body.force
            self.compute_body_force(state)
        self.grid_to_particles(state)
        self.advect_particles(state, dt)
        if self.has_body:
            # move the body: after the pressure solve (compute_body_force reads it), at
            # the end of the step, so the next mark_cells sees it in its new place
            state.body.step(dt, self.gravity)
            # then make room for it there: water it moved into goes back to its surface
            self.push_particles_out_of_body(state)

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
        # for each particle, find the nearby faces
        # add vel * w to each face, where vel = velocity of particle, w = delta_x / dx
        # add w to each weight factor
        # for each face factor, ff = ff / wf, where ff = face factor (vel[d]), wf = weight factor (weight[d])
        self._particles_to_grid_kernel()

    @ti.kernel
    def _particles_to_grid_kernel(self):
        for I in range(self.state.num_particles):
            for d in ti.static(range(self.dim)):
                faces_idx, diffs = self._face_stencil(self.state.x[I], d)
                for f in ti.static(ti.grouped(ti.ndrange(*([2] * self.dim)))):
                    w = self._stencil_weight(diffs, f)
                    face_idx = faces_idx + f
                    self.state.vel[d][face_idx] += w * self.state.v[I][d]
                    self.state.weight[d][face_idx] += w
        for d in ti.static(range(self.dim)):
            for I in ti.grouped(self.state.vel[d]):
                if self.state.weight[d][I] > 0:
                    self.state.vel[d][I] /= self.state.weight[d][I]

    def save_grid_velocities(self, state: FluidState) -> None:
        """Copy ``vel`` into ``vel_old`` so G2P can form the FLIP delta (vel - vel_old)."""
        self._save_grid_velocities_kernel()

    @ti.kernel
    def _save_grid_velocities_kernel(self):
        for d in ti.static(range(self.dim)):
            for I in ti.grouped(self.state.vel[d]):
                self.state.vel_old[d][I] = self.state.vel[d][I]

    def grid_to_particles(self, state: FluidState) -> None:
        """G2P: interpolate the new face velocities to the particles and blend
        v_p = flip_ratio * (v_p + interp(vel - vel_old)) + (1 - flip_ratio) * interp(vel)."""
        self._grid_to_particles_kernel()

    @ti.kernel
    def _grid_to_particles_kernel(self):
        for I in range(self.state.num_particles):
            self.state.v[I] = self.flip_ratio * (
                self.state.v[I] + self._flip_velocity_interp(I)
            ) + (1 - self.flip_ratio) * self._pic_velocity_interp(I)

    # --- Forces and boundaries ----------------------------------------------------------

    def apply_forces(self, state: FluidState, dt: float) -> None:
        """Add gravity (dt * g) to the vertical face velocities. The filter jet goes here later."""
        self._apply_gravity_kernel(dt)
        if self.jet_accel > 0:  # jet off by default -> dam_break stays
            self._apply_jet_kernel(dt)

    @ti.kernel
    def _apply_gravity_kernel(self, dt: float):
        for I in ti.grouped(self.state.vel[1]):
            self.state.vel[1][I] += dt * self.gravity

    @ti.kernel
    def _apply_jet_kernel(self, dt: float):
        # filter jet: push water in +x inside a small box next to the left wall
        dx = self.state.dx
        for I in ti.grouped(self.state.vel[0]):  # loop over all x-faces
            # where this x-face sits in the tank: on the cell boundary along x,
            # at the cell centre along the other axes
            #
            #           cell (i-1, j)      cell (i, j)
            #         +---------------+---------------+
            #         |               |               |
            #         |       .       |       .       |   <- cell centres at (i-0.5)*dx and (i+0.5)*dx
            #         |               |               |
            #         +---------------+---------------+
            #                         ^
            #                  x-face (i, j)
            #                  x = i * dx              (on the boundary)
            #                  y = (j + 0.5) * dx      (halfway up, like the cell centre)
            #
            # so: put every axis at the cell centre, then shift x back by half a cell
            # not handcrafted comment :(
            pos = (I + 0.5) * dx
            pos[0] -= 0.5 * dx

            inside = (
                dx <= pos[0] <= dx + self.jet_length
            )  # checks if the side of cell is in filter acceleration territory

            for k in ti.static(range(1, self.dim)):
                centre = centre = (
                    1.0 - dx - self.jet_radius
                )  # z axis (1-dx because wall is at 1 and first water at 1-dx)
                if ti.static(k == 1):
                    centre = self.jet_height  # y axis
                if abs(pos[k] - centre) > self.jet_radius:
                    inside = False

            has_water = self.state.weight[0][I] > 0
            if inside and has_water and self.state.vel[0][I] < self.jet_max_speed:
                # same as gravity (v += dt * a), but capped so jet cant speed up forever
                self.state.vel[0][I] = ti.min(
                    self.state.vel[0][I] + dt * self.jet_accel, self.jet_max_speed
                )

    @ti.func
    def is_solid(self, I):
        # a cell is wall if its on the edge of the tank on any axis
        solid = False
        for d in ti.static(range(self.dim)):  # default dim is 2/3
            if I[d] == 0 or I[d] == self.state.res - 1:
                solid = True
        return solid

    @ti.func
    def in_body(self, I):
        # a cell belongs to the body if its centre is inside it (sdf < 0)
        inside = False
        if ti.static(self.has_body):
            inside = self.state.body.sdf((I + 0.5) * self.state.dx) < 0
        return inside

    def mark_cells(self, state: FluidState) -> None:
        """Set ``cell_type``: SOLID for tank walls and the body, FLUID for cells containing
        particles, AIR otherwise."""
        # step() calls this, the kernel does the work
        self._mark_cells_kernel()

    # kernels cant take state as argument, so we use self.state
    @ti.kernel
    def _mark_cells_kernel(self):
        # label every cell as wall, body or air
        for cell in ti.grouped(self.state.cell_type):
            if self.is_solid(cell) or self.in_body(cell):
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
        """On faces adjacent to SOLID cells, set the normal velocity to the solid's: 0 at the
        tank walls, the body's velocity at the body (free-slip: only the normal part)."""
        self._enforce_boundaries_kernel()

    @ti.kernel
    def _enforce_boundaries_kernel(self):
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
                    # side touches a wall or the body
                    v = 0.0  # walls don't move
                    if ti.static(self.has_body):
                        if not (self.is_solid(prev_cell) or self.is_solid(next_cell)):
                            # no wall on either side, so the SOLID here is the body: water
                            # can't go through it, it has to move along d as fast as the body
                            # does at this point (this is how the body pushes the water)
                            pos = self._face_position(side, d)
                            v = self.state.body.velocity_at(pos)[d]
                    self.state.vel[d][side] = v

    @ti.func
    def _face_position(self, side, d: ti.template()):
        # where a face normal to d sits: on the cell boundary along d, at the cell centre
        # along the other axes (same as in _apply_jet_kernel)
        pos = (side + 0.5) * self.state.dx
        pos[d] -= 0.5 * self.state.dx
        return pos

    # --- Pressure projection ------------------------------------------------------------

    def compute_divergence(self, state: FluidState, dt: float) -> None:
        """divergence[I] = sum_d (vel[d][I + e_d] - vel[d][I]) / dx for FLUID cells, minus a
        density correction for cells with too many (or too few) particles."""
        self._compute_divergence_kernel()
        if self.density_strength > 0:
            self._count_particles_kernel()
            self._density_correction_kernel(dt)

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

    @ti.kernel
    def _count_particles_kernel(self):
        for cell in ti.grouped(self.particle_count):
            self.particle_count[cell] = 0.0
        for p in self.state.x:
            # smooth count: each particle spreads a weight of 1 over the 2^dim nearest cell
            # centres, with the same linear weights as P2G (cell centres sit at +0.5)
            g = self.state.x[p] * self.state.inv_dx - 0.5
            base = ti.floor(g, ti.i32)
            diffs = g - base
            for f in ti.static(ti.grouped(ti.ndrange(*([2] * self.dim)))):
                # += on a field is atomic in Taichi
                self.particle_count[base + f] += self._stencil_weight(diffs, f)

    @ti.kernel
    def _density_correction_kernel(self, dt: float):
        # Even with divergence-free grid velocities the particles slowly bunch together: the
        # grid only sees whole cells, not how particles sit inside them. Known PIC/FLIP issue.
        #
        # The pressure solve makes  div(new velocity) = divergence[cell]  - divergence[cell]
        #                                            = 0.
        # If we subtract a target T from divergence[cell] first, the new velocity ends up with
        # div = T instead of 0, i.e. the cell has a net outflow T (T < 0: net inflow).
        # Over one step that changes the cell's volume by T * dt (relative), so we pick
        #   T = strength * excess / dt,   excess = count / ppc - 1   (> 0: too many)
        # = "push out `strength` of the extra particles per step".
        for cell in ti.grouped(self.state.divergence):
            if self.state.cell_type[cell] == FLUID:
                # interior: water on all sides. Fluid cells never sit on the tank edge (that
                # layer is SOLID), so cell +- 1 is always inside the grid.
                interior = True
                for d in ti.static(range(self.dim)):
                    e = ti.Vector.unit(self.dim, d, ti.i32)
                    if (
                        self.state.cell_type[cell + e] != FLUID
                        or self.state.cell_type[cell - e] != FLUID
                    ):
                        interior = False
                excess = self.particle_count[cell] / self.ppc - 1.0
                # Interior cells: correct both ways (push apart AND pull together), otherwise
                # random over-full cells keep pushing and the water grows forever.
                # Surface cells are naturally part-empty: only ever push them apart.
                if excess > 0 or interior:
                    self.state.divergence[cell] -= self.density_strength * excess / dt

    def solve_pressure(self, state: FluidState, dt: float) -> None:
        """Solve the Poisson equation for ``pressure`` on FLUID cells (AIR: p = 0,
        SOLID: Neumann)"""
        # Jacobi: repeat, every round guesses get better
        pressure_iterations = 100
        for _ in range(pressure_iterations):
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

                new_p = 0.0
                # a water cell boxed in by solids on all sides (body against a wall) has no
                # equation for its pressure: keep 0 instead of dividing by 0 (NaN everywhere)
                if num_neighbours > 0:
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

    # --- Fluid -> body (two-way coupling) ----------------------------------------------

    def compute_body_force(self, state: FluidState) -> None:
        """Set ``state.body.force`` to the force the water's pressure puts on the body.

        Sum the pressure over the faces between a body cell and a FLUID cell, then smooth
        it over a few steps. Gravity is not part of it: RigidBody.step adds that itself."""
        self._pressure_force_kernel()
        self.smooth_body_force(state)

    @ti.kernel
    def _pressure_force_kernel(self):
        """Write the summed pressure force into ``self.state.body.force[None]``.

        Body cells: ``in_body(I)``, the same cells mark_cells made SOLID this step.
        Per axis d, for each face between a body cell and a FLUID cell, with face area
        ``dx^(dim-1)``: water on the + side pushes the body in -d (``F[d] -= p * area``),
        water on the - side pushes it in +d. Units: p is pressure / water density and
        ``body.mass`` is relative density * volume, so F / mass is in m/s^2.
        Reset the force first, it holds last step's value."""
        body = self.state.body
        res = self.state.res
        area = self.state.dx ** (self.dim - 1)  # face length in 2D, face area in 3D

        # serial part (before the loop): runs once per launch
        # keep last step's force for smooth_body_force, then start this step's sum at 0
        self.body_force_old[None] = body.force[None]
        body.force[None] = ti.Vector.zero(ti.f32, self.dim)
        # lowest cell of the search box: the cell holding the ball's lowest point, minus one
        # for margin. Only the start moves with the ball, the box size is a constant.
        lo = ti.floor((body.pos[None] - body.radius) * self.state.inv_dx, ti.i32) - 1

        # parallel part: one thread per cell of the box (body_box^dim cells, not res^dim)
        for offset in ti.grouped(ti.ndrange(*([self.body_box] * self.dim))):
            cell = lo + offset
            inside_grid = True
            for d in ti.static(range(self.dim)):
                if cell[d] < 0 or cell[d] >= res:
                    inside_grid = False
            # a body cell is never a wall cell, so cell +- 1 below is always inside the grid
            if inside_grid and self.in_body(cell) and not self.is_solid(cell):
                force = ti.Vector.zero(ti.f32, self.dim)
                for d in ti.static(range(self.dim)):
                    step = ti.Vector.unit(self.dim, d, ti.i32)
                    # water on the + side pushes the body towards -d
                    force[d] -= self._face_pressure(cell, step) * area
                    # water on the - side pushes the body towards +d
                    force[d] += self._face_pressure(cell, -step) * area
                # many threads add to the same vector: Taichi makes += on a field atomic
                body.force[None] += force

    @ti.func
    def _face_pressure(self, cell, step):
        """Pressure on the face between body cell ``cell`` and its neighbour ``cell + step``,
        0 if that neighbour isn't water.

        The body cell has no pressure of its own (the solver leaves it at 0 and never reads
        it), so extrapolate outward from the two water cells in line with the face: ``near``
        (centre 1/2 cell from the face) and ``far`` (3/2 cells). On a straight line through
        both: p_face = p_near + (p_near - p_far) / 2. Exact for still water, where p is
        linear in depth. If ``far`` isn't water (wall, body, or air, whose p = 0 is only the
        surface condition), fall back to p_near."""
        p = 0.0
        near = cell + step
        if self.state.cell_type[near] == FLUID:
            p = self.state.pressure[near]
            # near is water, so not a wall cell: far is at most the wall layer, inside the grid
            far = near + step
            if self.state.cell_type[far] == FLUID:
                p = 1.5 * p - 0.5 * self.state.pressure[far]
        return p

    def smooth_body_force(self, state: FluidState) -> None:
        """Damp the noise in ``state.body.force`` (unconverged Jacobi + density correction).

        ``self.body_force_smoothing`` in [0, 1): 0 = use this step's force as is, closer to 1
        = more of the previous steps' force is kept.

        force = s * old + (1 - s) * new, with old = last step's *smoothed* force. Applied
        every step, that is an exponential moving average: a step's raw force still counts
        with weight (1 - s) * s^k after k more steps, so the noise is averaged over about
        1 / (1 - s) steps (s = 0.8: ~5 steps = 0.025 s at dt 0.005). A steady force comes out
        unchanged, it only lags behind changes by about as long."""
        if self.body_force_smoothing > 0.0:
            self._smooth_body_force_kernel()

    @ti.kernel
    def _smooth_body_force_kernel(self):
        s = self.body_force_smoothing
        new = self.state.body.force[None]
        self.state.body.force[None] = s * self.body_force_old[None] + (1.0 - s) * new

    def max_body_dt(self, state: FluidState) -> float:
        """Largest time step for which the body moves at most ``body_max_cells_per_step``
        cells. ``inf`` without a body or while it is at rest with no force on it.
        App.step_frame splits its steps so none is longer than this.

        RigidBody.step is semi-implicit Euler: v' = v + a dt, then x' = x + v' dt, so one
        step moves the body by v dt + a dt^2. Keeping that within the allowed distance
        L = max_cells * dx means |v| dt + |a| dt^2 <= L, a quadratic in dt:

            dt = (-|v| + sqrt(|v|^2 + 4 |a| L)) / (2 |a|)

        At rest that is sqrt(L * mass / |F|); with no force it is L / |v|.
        a = (pressure force + gravity) / mass. The pressure force is last step's (body.force
        still holds it when this runs, before the step)."""
        if not self.has_body:
            return math.inf
        body = state.body
        allowed = self.body_max_cells_per_step * state.dx  # L
        speed = float(body.vel[None].norm())
        force = body.force[None].to_numpy()
        force[1] += body.mass * self.gravity  # same total force as RigidBody.step uses
        accel = float((force**2).sum() ** 0.5) / body.mass
        if accel > 0.0:
            # the stable form of the root above: same value, no cancellation when |v| is
            # large (-|v| + sqrt(...) would subtract two almost equal numbers)
            return 2.0 * allowed / (speed + math.sqrt(speed**2 + 4.0 * accel * allowed))
        if speed > 0.0:
            return allowed / speed
        return math.inf

    # --- Particles ----------------------------------------------------------------------

    def advect_particles(self, state: FluidState, dt: float) -> None:
        """Move particles through the grid velocity (RK2), keeping them inside the tank. Out of
        the body they are pushed at the end of the step (push_particles_out_of_body)."""
        self._advect_particles_kernel(dt)

    @ti.kernel
    def _advect_particles_kernel(self, dt: float):
        # Move with the GRID velocity, not with v[I]. Only the grid velocity came out of the
        # pressure solve, so only it is divergence-free (as much flows into a cell as out).
        # v[I] is 95% FLIP: each particle's own history, so neighbours disagree a little and
        # moving with it squeezes the water together step by step (= lost volume).
        # v[I] is not touched here: it is what the particle carries into the next P2G.
        for I in range(self.state.num_particles):
            x0 = self.state.x[I]
            # RK2 (midpoint): half a step to see where the particle is heading, then the
            # full step with the velocity found there. Follows curved flow better than
            # one straight Euler step x0 + dt * u(x0).
            mid = self._clamp_to_tank(x0 + 0.5 * dt * self._grid_velocity_at(x0))
            # clamp: safety net only, the grid velocity is already 0 into the walls
            self.state.x[I] = self._clamp_to_tank(x0 + dt * self._grid_velocity_at(mid))

    @ti.func
    def _clamp_to_tank(self, pos):
        dx = self.state.dx
        lo = dx * 1.001  # clipping coordinates for the 1^3 cube
        hi = (self.state.res - 1) * dx * 0.999  # change when the clipping box is different
        return ti.math.clamp(pos, lo, hi)

    def push_particles_out_of_body(self, state: FluidState) -> None:
        """Move particles inside the body (sdf < 0) straight out to its surface, along the
        sdf gradient (the direction in which the distance grows fastest)."""
        self._push_out_of_body_kernel()

    @ti.kernel
    def _push_out_of_body_kernel(self):
        # The grid already keeps the water out of the body (its faces move with the body), but
        # only up to interpolation and time-step errors, and the body moves after the water.
        # Like the tank clamp, this is the safety net that guarantees no water is inside.
        # x changes, v doesn't: if v still points into the body, the next step's
        # enforce_boundaries overrides that on the body's faces and G2P corrects v.
        for I in range(self.state.num_particles):
            x = self.state.x[I]
            phi = self.state.body.sdf(x)  # < 0: inside, -phi = how deep
            if phi < self.push_margin:
                # one step of length (margin - phi) along the normal lands on the surface
                # (+ margin), exactly for a sphere or a box, whose sdf is the true distance
                x += (self.push_margin - phi) * self._body_normal(x)
                # tank clamp last: a particle outside the grid would break P2G
                self.state.x[I] = self._clamp_to_tank(x)

    @ti.func
    def _body_normal(self, p):
        # gradient of the sdf by central differences: works for any shape that has an sdf
        # (the box later), not just the sphere
        h = 0.1 * self.state.dx
        grad = ti.Vector.zero(ti.f32, self.dim)
        for d in ti.static(range(self.dim)):
            e = h * ti.Vector.unit(self.dim, d, ti.f32)
            grad[d] = self.state.body.sdf(p + e) - self.state.body.sdf(p - e)
        n = ti.Vector.unit(self.dim, 1, ti.f32)  # exactly at the centre: no direction, go up
        length = grad.norm()
        if length > 1e-9:
            n = grad / length
        return n

    @ti.func
    def _grid_velocity_at(self, pos):
        """Grid velocity at any position: per axis d, the (bi/tri)linear mix of the 2^dim
        faces normal to d around ``pos`` (the same stencil and weights as G2P)."""
        u = ti.Vector.zero(ti.f32, self.dim)
        for d in ti.static(range(self.dim)):
            base, diffs = self._face_stencil(pos, d)
            for f in ti.static(ti.grouped(ti.ndrange(*([2] * self.dim)))):
                u[d] += self._stencil_weight(diffs, f) * self.state.vel[d][base + f]
        return u

    # --- Interpolation functions --------------------------------------------------------

    @ti.func
    def _pic_velocity_change(self, d: ti.template(), idx) -> ti.f32:
        return self.state.vel[d][idx]

    @ti.func
    def _flip_velocity_change(self, d: ti.template(), idx) -> ti.f32:
        return self.state.vel[d][idx] - self.state.vel_old[d][idx]

    @ti.func
    def _flip_velocity_interp(self, particle_idx: int):
        return self._velocity_interp(particle_idx, self._flip_velocity_change)

    @ti.func
    def _pic_velocity_interp(self, particle_idx: int):
        return self._velocity_interp(particle_idx, self._pic_velocity_change)

    @ti.func
    def _velocity_interp(self, particle_idx: int, velocity_func: ti.template()):
        vel = ti.Vector.zero(ti.f32, self.dim)
        weight = vel
        ans = vel
        for d in ti.static(range(self.dim)):
            faces_idx, diffs = self._face_stencil(self.state.x[particle_idx], d)
            for f in ti.static(ti.grouped(ti.ndrange(*([2] * self.dim)))):
                w = self._stencil_weight(diffs, f)
                face_idx = faces_idx + f
                vel[d] += w * velocity_func(d, face_idx)
                weight[d] += w
            ans[d] = vel[d] / weight[d] if weight[d] > 0 else 0
        return ans

    @ti.func
    def _face_stencil(self, pos, d: ti.template()):
        """Index of the lower corner of the 2^dim faces normal to axis ``d`` around ``pos``,
        and the position's fractional offset from that corner (each entry in [0, 1)).

        Faces normal to ``d`` sit at whole-number positions along ``d`` and at cell centres
        (+0.5) along the other axes, so shift by 0.5 on every axis except ``d``."""
        g = pos * self.state.inv_dx - 0.5
        g[d] += 0.5
        base = ti.floor(g, ti.int32)
        return base, g - base

    @ti.func
    def _stencil_weight(self, diffs, f: ti.template()):
        """Bi/trilinear weight of the stencil face at offset ``f`` (each entry 0 or 1)."""
        w = 1.0
        for k in ti.static(range(self.dim)):
            w *= f[k] * diffs[k] + (1 - f[k]) * (1 - diffs[k])
        return w
