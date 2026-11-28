# Fixing the volume loss: what was changed and why

Branch `fix-volume-loss`, based on `filter-jet` (PR #4). Follows Niko's report
*"AquaFLIP: why the water loses volume, and how to fix it"* (PDF attached to PR #4), with
three changes to his proposal, explained in [Deviations from the PDF](#deviations-from-the-pdf).

## Result in one table

2D at res 64, `dt=0.005`, 2 substeps, `flip_ratio=0.95`. **ppc** = particles per cell that
contains water (starts at 4; higher means the water is squeezed). **level** = height of the
water surface (exact only when the water is at rest; the target is what it would be with no
loss).

| | 2D dam_break, 10 s<br>level (target 0.293) | 2D aquarium + jet, 10 s<br>ppc (target 4) | 2D still aquarium<br>mean speed | 3D dam_break, 8 s<br>level (target 0.293) |
| --- | --- | --- | --- | --- |
| before (`filter-jet`) | 0.165, ppc 7.65 | 9.15 | 0.0002 m/s | 0.198 (Niko's PDF) |
| Fix 1 only | 0.210, ppc 5.53 | 6.22 | 0.0001 m/s | 0.276, still sinking |
| Fix 1 + Fix 2 as in the PDF, strength 0.05 | – | – | **0.2–0.37 m/s** (churns) | – |
| Fix 1 + Fix 2, strength 0.02, integer count | 0.304 (+4 %) | ≈3.96 | 0.001 m/s | 0.308 (+5 %) |
| **final: Fix 1 + Fix 2, 0.02, smooth count** | **0.294 (+0.3 %)** | **4.03** | **0.0003 m/s** | **0.295 (+0.7 %)** |

Before the fix the jet squeezed the aquarium to more than twice its density in 10 s (the
water level dropped from 0.70 to 0.31). Now the volume stays within about 1 % at res 64.

## The three commits

### 1. `diagnostics.py`: a way to measure volume (commit `ea9e4a0`)

**What.** `src/aquaflip/diagnostics.py`, four NumPy functions that only need particle
positions:

- `wet_cells`: how many cells contain at least one particle (that times dx^dim is the volume)
- `particles_per_wet_cell`: the density
- `settled_level`: the height of the water surface, from the mean particle height
  (a flat, evenly filled layer from the floor to height h has mean height floor + h/2)
- `expected_level`: the level the water should settle at if nothing is lost (the
  initially filled cells spread over the tank floor)

**Why first.** Before changing physics code we needed a number that says "better" or
"worse". Otherwise we can't show (or check) that a fix works. `scripts/measure_volume.py`
runs any scene headless and prints these numbers over time. Every number in this report
comes from it.

### 2. Fix 1: move particles with the grid velocity, using RK2 (commit `a76194f`)

**What.** In `flip.py`, `_advect_particles_kernel` used to do `x += v[I] * dt`. Now it
reads the grid velocity at the particle's position (`_grid_velocity_at`, the same
interpolation as G2P) and takes a midpoint (RK2) step:

```
mid   = x0 + dt/2 * u_grid(x0)      # half a step: where is the particle heading?
x_new = x0 + dt   * u_grid(mid)     # full step with the velocity found there
```

`v[I]` is no longer changed during advection. It stays the FLIP velocity from G2P, which
the particle carries into the next P2G.

**Why.** The pressure solve guarantees one thing: the **face velocities on the grid** are
divergence-free, i.e. as much water flows into every cell as out of it. That guarantee is
what keeps the volume constant. But `v[I]` is not that field: with `flip_ratio = 0.95` it is
95 % the particle's own old velocity plus the grid *change*. Neighbouring particles keep
slightly different histories, so their velocities don't add up to a divergence-free
flow, and moving them with `v[I]` squeezes them together a little each step.

*Why RK2 and not just `x += u_grid(x) * dt`?* The flow curves (the dam break wave, the jet
circulating). A straight Euler step cuts corners on curved paths. The midpoint step
follows them much better for the cost of one extra interpolation.

*Why the wall clamp still exists but no longer zeroes `v[I]`.* `enforce_boundaries`
already sets the grid velocity into the walls to 0, so the interpolated velocity can't push
particles through a wall. The clamp is only a safety net for rounding.

**On Gunev's question: "isn't that why we combine PIC and FLIP in G2P?"** No. The
PIC/FLIP blend decides **what velocity a particle remembers** (PIC: smooth but loses
energy, FLIP: lively but noisy). It doesn't decide **what moves the particle**. Those are two
separate choices, and in standard FLIP (Zhu & Bridson 2005, Bridson's book) particles are
always moved through the grid velocity. (And blending alone can't fix the volume: even pure
PIC, with grid advection, still loses about 30 % in 10 s in Niko's measurements. That is
what Fix 2 is for.)

**Result.** It helps a lot, but not completely: the still aquarium is now exactly 4.00
particles per cell (it used to creep up), but with the jet it still reaches 6.2 after 10 s.

### 3. Fix 2: density correction in the pressure solve, plus tests (commit `8e8b9a4`)

**Why we need it on top of Fix 1.** The grid only "sees" whole cells: the pressure solve
keeps the flow *between cells* balanced but knows nothing about where the particles sit
*inside* a cell. Small interpolation and time-step errors let particles drift together
anyway. This is a known weakness of all PIC/FLIP methods, not anyone's bug. It just wasn't
in the plan (as Niko said).

**The idea.** Normally the pressure solve takes the measured `divergence` and finds a
pressure that cancels it, so the new velocity has divergence 0. If we subtract a target
`T` from `divergence` before the solve, the new velocity ends up with divergence `T`
instead: the cell gets a small net **outflow** `T` (or inflow if `T < 0`). Over one step
that changes the cell's volume by `T * dt`. So we choose

```
excess = density / ppc - 1                # > 0: too many particles, < 0: too few
T      = density_strength * excess / dt   # remove 2 % of the excess per step
divergence[cell] -= T
```

This is the "divergence factor for dense cells" from Gunev's slides. Code:
`_count_particles_kernel` and `_density_correction_kernel` in `flip.py`, called from
`compute_divergence` (which now also gets `dt`).

**Interior vs surface cells.** Interior cells (water on all sides) are corrected both ways:
over-full cells are pushed apart, under-full ones pulled together. Surface cells are
naturally only partly full, so pulling them "up to 4 particles" would be wrong; they are
only ever pushed apart. As Niko measured, the one-sided version everywhere keeps
expanding the water (to 124–160 %): random over-full cells always exist, and nothing ever
pulls back.

**Tests** (`tests/test_volume.py`, about 23 s on CPU):

- `test_jet_keeps_volume`: aquarium + jet, 5 s at res 32: particles per cell within 5 % of 4.
  Fails on the old code (4.69) and with Fix 1 only (4.37).
- `test_dam_break_settles_at_expected_level`: level within 10 % of the target. Fails on
  the old code (−16 %).
- `test_still_water_stays_still`: aquarium without jet, 2 s at res 64: mean speed below
  0.01 m/s. Fails with strength 0.05 (0.26 m/s). This guards against the side effect
  below.

## Deviations from the PDF

1. **Strength 0.02 instead of 0.05, and it's a CLI option** (`--density-strength`,
   0 = off). With 0.05 the volume was fine, but the **still aquarium started churning**
   (mean speed 0.2–0.37 m/s instead of ~0). The reason is that the correction is a velocity
   on the grid, so G2P adds it to every particle's FLIP velocity (`v += vel - vel_old`),
   and FLIP keeps 95 % of it step after step. The push builds up like a force and the
   water sloshes. At 0.01–0.02 the still water stays calm and the volume is still held.
2. **Smooth particle count instead of an integer count per cell.** With integer counts the
   water ended up a little too *high*: +4 % (2D) and +5 % (3D) at res 64, +9.5 % at res 32. The
   count is noisy (one particle more or less is ±25 % at 4 per cell), and surface cells only
   ever get pushed, so the noise adds up to expansion. Now every particle spreads a weight
   of 1 over its 2^dim nearest cell centres with the same linear weights as P2G
   (`_stencil_weight`). The total is the same, but it changes smoothly as a particle moves.
   This brought the error down to +0.3 % (2D) and +0.7 % (3D) at res 64, +3 % at res 32.
3. **`dt` is passed in** to `compute_divergence` instead of reading `self.cfg.dt`, so the
   correction stays right if the step size ever changes.

## Known limitations / possible next steps

- **The correction still feeds into the FLIP velocities.** That is why the strength has to
  stay small. The cleaner (but longer) approach is to apply the density correction only to
  particle *positions*: a second pressure solve after G2P whose result is used for
  advection but never enters `v[I]` (Kugelstadt et al. 2019, "Implicit density projection
  for volume conserving liquids"). It costs a second pressure solve per step.
- **Dam break keeps sloshing a bit longer** with the correction (mean speed 0.30 vs 0.17 m/s
  at 10 s in 2D), i.e. it adds a little energy. Same cause as above.
- **Slight over-expansion at low resolution** (+2–3 % at res 32), because more of the
  water is "surface" there.
- **No velocity extrapolation into air.** With Fix 1, particles at the surface read grid
  faces that the pressure solve never touched. It doesn't affect volume measurably, but it's
  the usual next step for a cleaner surface.
- **Jacobi with 100 iterations** is unconverged at res 64, but Niko measured that 5000
  iterations barely change the volume. Switching to CG is a speed question, not a volume one.

## How to reproduce

```bash
uv run pytest tests/test_volume.py                                     # the three checks
uv run aquaflip --dim 2 --scene aquarium --jet-accel 5                 # watch it (GUI)
uv run aquaflip --dim 2 --scene aquarium --jet-accel 5 --density-strength 0   # Fix 1 only
uv run python scripts/measure_volume.py 2 aquarium 10 jet_accel=5      # the numbers
uv run python scripts/measure_volume.py 2 aquarium 10 density_strength=0.05   # the churning
```

To compare with the original behaviour, check out `filter-jet` and run the same script
(copy `diagnostics.py` and the script over, they don't exist there).
