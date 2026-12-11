# AquaFLIP

Hybrid FLIP/PIC simulation of water in an aquarium, in Python with [Taichi](https://www.taichi-lang.org/)
(GPU via Metal on macOS, CUDA on NVIDIA, otherwise Vulkan or CPU). Runs in 2D or 3D.

## Setup

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 and `taichi==1.7.4` are pinned (Taichi has no
newer build).

```bash
uv sync                      # core: taichi, numpy (+ pytest, ruff)
uv sync --extra debug        # + polyscope for grid-field debugging
uv sync --extra surface      # + pysplashsurf for surface meshes
uv sync --extra verify       # + pySPlisHSPlasH (Mac wheel needs macOS 26+)
```

## Run

```bash
uv run aquaflip --dim 2                              # 2D, live GGUI window
uv run aquaflip --dim 3 --res 64                     # 3D (right-drag to orbit, WASDQE to move)
uv run aquaflip --dim 3 --no-gui --frames 200 --export npz --output-dir output/run1
uv run aquaflip --dim 3 --viz blender --frames 200 --output-dir output/run1   # PLY per frame for Blender
uv run aquaflip --dim 2 --scene aquarium --body sphere   # drop a ball into the aquarium
uv run aquaflip --dim 3 --res 64 --scene aquarium --body sphere --body-density 0.5   # a ball that floats
uv run aquaflip --help                               # all options
```

All options are fixed at startup; 2D/3D cannot change during a run.

**Blender (4.2+):** install `scripts/aquaflip_blender_addon.py` once (Edit > Preferences > Add-ons > ⌄ > Install from Disk), then File > Import > AquaFLIP particles and pick any `frame_XXXXX.ply` of a run. View it in Rendered mode (Z > Rendered). After the add-on changes, install it again (Blender keeps its own copy).

## Layout

| Path | Role |
| --- | --- |
| `config.py` | `SimConfig` + CLI flags: every run-time selector |
| `app.py` | `App`: owns state + components, runs the main loop |
| `state.py` | `FluidState`: particle fields and the staggered MAC grid, sized by `dim` |
| `scenes.py` | initial conditions (`dam_break`) |
| `sim/flip.py` | `FlipSolver`: one method per FLIP stage (P2G, forces, pressure, G2P, advect); the body is SOLID and pushes the water (`docs/solid_to_fluid.md`), the water's pressure pushes it back |
| `sim/rigid_body.py` | `RigidBody`: the dropped ball (`sdf`, `velocity_at`, integrator, wall bounce) |
| `sim/scripted_body.py` | `ScriptedBody`: a body on a fixed path, for testing the coupling without physics |
| `viz/` | `TaichiVisualizer` (GGUI), `BlenderVisualizer` (per-frame PLY in `<output-dir>/blender/`), `NullVisualizer` |
| `export/` | `NpzExporter` (per-frame `x`, `v`), `NullExporter` |
| `diagnostics.py` | volume checks from particle positions: wet cells, particles per cell, settled level |

Kernels are written once for both dimensions (`ti.grouped`, `ti.static(range(dim))`).

## Tests

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
