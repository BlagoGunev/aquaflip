# Part B: the body pushes the water (one-way coupling)

Branch `solid-to-fluid`, based on `rigid-body` (PR #6, Nikola's part A: the `RigidBody` with
`sdf`, `velocity_at` and the integrator). Follows the plan *"AquaFLIP: rigid-body coupling
plan"*, column B. Part C (the water pushes back) builds on this.

## Result in one table

A ball (radius 0.08) moved on a fixed path through the still aquarium (water up to 0.7). The
path ignores gravity and the water, so everything the water does comes from this code.
**ppc** = particles per cell that contains water (target 4 in 2D, 8 in 3D; higher means the
water is squeezed). **pushed** = particles the safety net (push-out) had to move per step,
which shows how much of the work the grid does on its own. **wetted** = share of the cells
next to the ball that hold water while it is under the surface (1 = no gap around the ball).

| 2D, res 64 | ppc | pushed per step | wetted |
| --- | --- | --- | --- |
| **sway** (under water, back and forth, up to 0.79 m/s), 10 s | **4.01–4.05** | **~2** of 10 591 | **0.97–1.00** |
| **plunge** (in through the surface and out again, 3 times), 9 s | **3.95–3.99** | **0–2** | **0.97–1.00** |
| control: sway, ball SOLID but its faces at 0 (a wall that doesn't move) | 4.26 | ~190 | 0.77–0.87 |
| control: sway, ball not marked at all (only the push-out) | 5.6 | ~1000 | – |

3D at res 32: sway 4 s ppc 7.89–7.98, plunge 3 s ppc 7.89–8.00, at most 17 of 158 000
particles pushed per step.

**Archimedes check.** Lower the ball slowly into the water and hold it there: the surface
must rise by (ball volume) / (tank floor area), because the water has to go somewhere. At res
64 it rises 0.0202, the formula says 0.0208 (97 %). At res 32 the rise is less than one cell
and the measurement is coarse (116 %).

**Without a body nothing changes.** All body code sits behind `ti.static(self.has_body)`, so
without one it isn't compiled and the kernels are the same as before. The 23 old tests pass
unchanged.

## The idea in three sentences

The pressure solve already makes sure that, in every water cell, as much water flows in as
flows out. If the faces where the water touches the ball carry the **ball's velocity**
instead of 0, then a ball moving into a cell counts as "flow in", and the pressure solve has
to push exactly that much water out the other sides. So the water moves out of the ball's
way because it can't be compressed, and we never compute that motion ourselves.

## What was changed and why

### 1. `mark_cells`: the body's cells become SOLID

**What.** `in_body(cell)`: a cell belongs to the body if its centre is inside it,
`sdf(centre) < 0`. `_mark_cells_kernel` marks it SOLID like a wall cell.

**Why.** Everything downstream already handles SOLID correctly: the Jacobi stencil leaves
SOLID neighbours out (Neumann boundary), `_apply_pressure_gradient` doesn't touch faces
next to SOLID, and the density correction only looks at FLUID cells. Using the existing cell
type instead of a new one means none of that code had to change.

*Why the cell centre?* It is the standard way to turn a shape into grid cells (Bridson), and
it works for any shape that has a signed distance, so the box (part A's stretch goal) will
just work.

### 2. `enforce_boundaries`: faces next to the body move with it

**What.** A face next to a SOLID cell gets velocity 0 if one of its two cells is a tank
wall (`is_solid`), otherwise the SOLID cell is the body and the face gets
`body.velocity_at(face position)[d]`: the body's velocity along the face's axis.

**Why.** This is the one line that makes the body push the water. The face velocities go into
`compute_divergence`, so the pressure solve sees the body's motion as flow into or out of the
neighbouring water cells and balances it. Using `velocity_at` (not `vel` directly) means a
spinning box will also be right later (`v + ω × r`), without changing this code.

*Free-slip.* Only the normal part is set (a face normal to x gets the x velocity), so the water
can slide along the ball, just as along the tank walls. Making it stick (no-slip) would also
need the tangential faces, and viscosity, which the solver doesn't have.

*Control experiment.* With the faces at 0 (the old behaviour), the solve treats the ball as a
wall that isn't moving. The ball then moves into water every step, and the push-out has to
move ~190 particles a step instead of ~2. The water gets squeezed (ppc 4.26) and gaps open
around the ball (wetted 0.8).

### 3. `push_particles_out_of_body`: the safety net

**What.** A particle inside the body (`sdf < 0`) is moved along the sdf gradient (computed
with central differences, so it works for any shape) to just outside the surface
(`push_margin` = 1 % of a cell). Then it is clamped into the tank, as in advection.

**Why.** The grid keeps the water out on its own up to interpolation and time-step errors,
which leaves ~2 particles a step. This catches those, like the tank clamp does at the walls.
Only `x` changes, not `v`: if `v` still points into the body, the next `enforce_boundaries`
overrides it on the body's faces and G2P corrects it.

*When.* After the body has moved (`body.step` at the end of `step`), not during advection.
That way the next `mark_cells` never finds water inside the body. Pushing before the body
moves would leave a layer of particles inside it at the start of every step.

### 4. Smaller things

- **Water can't start inside the body** (`App.from_config`). With `--body-height 0.4` the
  ball starts in the water: the particles there are left out (the ball takes up that space).
  Otherwise the first push-out would cram them all into an over-full shell.
  `RigidBody.sdf_of_points` evaluates the body's sdf on NumPy points for this.
- **Jacobi guard.** A water cell boxed in by solids on all sides (possible once the body
  touches a wall, e.g. a box in a corner) has no neighbour for its pressure equation:
  `num_neighbours = 0`. The guard keeps p = 0 there instead of dividing by 0, which would
  turn the whole pressure field into NaN within a few iterations. It can't happen without a
  body, so the old results are unchanged.
- **`ScriptedBody`** (`sim/scripted_body.py`): a `RigidBody` that follows a path
  (`sway`, `plunge`) and ignores forces. This is the plan's milestone setup, and it lets B be
  tested without C.

## The plan's edge case: "cells the body just left have stale velocities"

The plan suggests copying velocities in from neighbouring faces there. **We measured it and
didn't need it**, because of how our solver works. The advice is for grid-only solvers that
keep velocities on the grid from step to step. Ours rebuilds the grid from the particles
every step (`clear_grid` then P2G), so nothing on the grid is ever stale. Measured over 800
steps of sway at res 64 (a one-off check that hooks into the step, not in the repo):

- 97–98 % of the cells the ball leaves are FLUID in the same step (water flows in behind it).
- 0 of their 5 620 faces were without particle data after P2G.
- Their pressure differs from the mean of their water neighbours by 2.3 % (median; 95th
  percentile 7.4 %). Water cells next to the ball that were water before: 1.8 % (9.9 %). So
  the pressure there is as good as anywhere else next to the ball.

## Free drop (part A + B, no C yet)

`uv run aquaflip --dim 2 --scene aquarium --body sphere`: the ball falls through the water as
if through air (nothing slows it down yet, that is part C), pushes the water aside, pulls an
air cavity down behind it that collapses with a jet at the surface, bounces off the floor
and comes to rest. Stable all the way, no NaN, ppc 3.95–4.05.

## For part C

- **Where to sum the pressure:** faces between a body cell (SOLID and not `is_solid`, or
  `in_body`) and a FLUID cell. On such a face along axis d, with face area `dx^(dim-1)`: water
  on the + side pushes the body in −d (`F[d] -= p * area`), water on the − side pushes in +d.
  For still water that gives (p below − p above) · area = buoyancy.
- **Units:** the solver's pressure is pressure / water density (water density 1), and
  `RigidBody.mass` is relative density × volume, so `F / mass` is directly in m/s².
- **When:** after `apply_pressure_gradient` and before `state.body.step` in `FlipSolver.step`.
  The body moves after that, then the push-out runs.
- **Noise:** the density correction also changes the pressure (it adds a small target
  divergence), and 100 Jacobi iterations are unconverged. Expect a noisy force (plan: smooth it).

## Known limitations

- **Fast bodies leave empty space that counts as air.** In this solver every empty cell is
  air at p = 0, so when the ball moves faster than the water can follow, the gap behind it is
  a "bubble" at atmospheric pressure. Real water would be sucked in much harder. It shows up
  in the free drop only (the ball bounces off the floor at ~2 m/s and leaves a pocket below
  it, closed again by t = 1 s). With part C the ball will be much slower.
- **Speed limit.** In the free drop the ball reaches 3.9 m/s at the floor, 1.3 cells per
  step, over the plan's one-cell limit. It stays stable, but the `dt` limit (part C) should
  cap it.
- **Thin hidden layer.** Particles just outside the sphere but in a cell whose centre is
  inside it are in a SOLID cell, so the grid doesn't count them as water. They move with the
  ball and come back when it moves away (20 on average, at most 41 of 10 591 in 2D sway at
  res 64).
- **Body cells are inside, not overlapping.** A cell only becomes SOLID if its centre is in
  the body, so at res 32 the ball (2.5 cells radius) is quite blocky. Higher resolution
  helps.

## How to reproduce

```bash
uv run pytest tests/test_solid_to_fluid.py                 # unit tests + milestone, ~20 s
uv run python scripts/measure_coupling.py 2 sway 10        # the numbers in the table
uv run python scripts/measure_coupling.py 2 plunge 9
uv run python scripts/measure_coupling.py 3 sway 4 res=32
uv run python scripts/measure_coupling.py 2 sway 10 gui    # watch the ball stir the water
uv run aquaflip --dim 2 --scene aquarium --body sphere     # free drop (A + B)
```
