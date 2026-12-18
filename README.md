# AquaFLIP

Water in an aquarium, simulated with the hybrid FLIP/PIC method in Python and
[Taichi](https://www.taichi-lang.org/). The same code runs in 2D and 3D, on the GPU (Metal,
CUDA, Vulkan) or on the CPU.

<p align="center">
  <img src="docs/media/aquarium.gif" width="720" alt="Blender render of the simulated aquarium: a filter jet pushes water across the tank while a ball sinks to the bottom">
</p>

<p align="center">
  <img src="docs/media/dam_break_3d.gif" width="32%" alt="3D dam break">
  <img src="docs/media/ball_jet_3d.gif" width="32%" alt="3D ball dropped into the stream of the filter jet">
  <img src="docs/media/ball_2d.gif" width="32%" alt="2D aquarium with a ball">
</p>
<p align="center"><sub>3D dam break &nbsp;·&nbsp; a ball dropped into the filter jet (water drawn see-through) &nbsp;·&nbsp; a ball in the 2D aquarium</sub></p>

## Features

- **FLIP/PIC on a staggered MAC grid.** Particles carry the water and the grid makes it
  incompressible (Jacobi pressure solve with free-surface and wall boundaries). `--flip-ratio`
  blends between lively FLIP (`1`) and smooth, damped PIC (`0`). The default is `0.95`.
- **Volume conservation.** Plain FLIP slowly loses water as particles bunch up. RK2 advection
  through the grid velocity and a density correction in the pressure solve keep the water level
  within 1 % of the exact value.
- **Filter jet.** A pump next to the left wall pushes water across the tank.
- **Two-way coupled rigid body.** A ball that sinks or floats depending on its density. It pushes
  the water out of its way, and the water's pressure pushes back.
- **One code base for 2D and 3D.** Every kernel is written once and works in both dimensions.
- **Offline rendering.** Per-frame PLY export with a Blender add-on, or NPZ for other tools.

<p align="center">
  <img src="docs/media/volume_fix.gif" width="600" alt="2D aquarium with the filter jet: before the volume fix the water level drops to less than half, after the fix it stays">
  <br><sub>2D aquarium with the filter jet, before (left) and after (right) the volume fix, 2x speed</sub>
</p>

## Getting started

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 and `taichi==1.7.4` are pinned (Taichi has no
newer build).

```bash
uv sync
uv run aquaflip --dim 2                                    # 2D dam break in a live window
uv run aquaflip --dim 3 --res 64                           # 3D (right-drag to orbit, WASDQE to move)
uv run aquaflip --dim 3 --scene aquarium --jet-accel 5 --body sphere   # aquarium with jet and ball
uv run aquaflip --dim 3 --scene aquarium --body sphere --body-density 0.5   # a ball that floats
uv run aquaflip --dim 2 --flip-ratio 0                     # pure PIC, for comparison
uv run aquaflip --help                                     # all options
```

All options are fixed at startup, so 2D/3D and the resolution cannot change during a run.

Optional extras: `uv sync --extra debug` (polyscope), `--extra surface` (pysplashsurf for
surface meshes), `--extra verify` (pySPlisHSPlasH; its Mac wheel needs macOS 26+).

## Rendering in Blender

```bash
uv run aquaflip --dim 3 --viz blender --frames 200 --output-dir output/run1   # one PLY per frame
uv run aquaflip --dim 3 --viz none --frames 200 --export npz --output-dir output/run1   # or NPZ
```

In Blender 4.2+, install `scripts/aquaflip_blender_addon.py` once (Edit > Preferences > Add-ons >
Install from Disk), then use File > Import > AquaFLIP particles and pick any `frame_XXXXX.ply` of
the run. Install it again after changing the add-on, because Blender keeps its own copy.

## Project layout

<details>
<summary>Where things live in <code>src/aquaflip/</code></summary>

| Path | Role |
| --- | --- |
| `config.py` | `SimConfig` and the CLI flags |
| `app.py` | `App`: owns the state and components, runs the main loop |
| `state.py` | `FluidState`: particle fields and the staggered MAC grid, sized by `dim` |
| `scenes.py` | initial conditions (`dam_break`, `aquarium`) |
| `sim/flip.py` | `FlipSolver`: one method per stage (P2G, forces, pressure, G2P, advection) and the coupling with the body |
| `sim/rigid_body.py` | `RigidBody`: the ball (signed distance, integrator, wall bounce) |
| `sim/scripted_body.py` | `ScriptedBody`: a body on a fixed path, for testing the coupling |
| `viz/` | live GGUI window, per-frame PLY for Blender, or no output |
| `export/` | NPZ export of particle positions and velocities |
| `diagnostics.py` | volume checks from particle positions |

</details>

Development notes with measurements: [volume conservation](docs/volume_loss_fix.md) and
[body-to-water coupling](docs/solid_to_fluid.md).

## Tests

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## References

- P. Centeno and J. M. Pereira. *Fluid Implicit Particle Simulation for CPU and GPU.* 2024.
  [arXiv:2404.01931](https://arxiv.org/abs/2404.01931)
- Z. Qu, M. Li, F. de Goes and C. Jiang. *The Power Particle-In-Cell Method.* ACM Transactions on
  Graphics 41(4), 2022.

---

By Nikola Petrovic, Blago Gunev and Valentin Graf. Course project for Physically-Based
Simulation, HS 2026.
