"""Run configuration.

Every choice that shapes the simulation (2D vs 3D, resolution, backend, which components to
use) is made here, before ``ti.init`` and before any Taichi field is allocated. None of it can
change while the program runs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import taichi as ti

ARCHS = ("gpu", "cpu", "metal", "cuda", "vulkan")
SOLVERS = ("flip",)
VISUALIZERS = ("ggui", "blender", "none")
EXPORTERS = ("none", "npz")
SCENES = ("dam_break", "aquarium")
BODIES = ("none", "sphere")


@dataclass
class SimConfig:
    # --- Dimension and resolution -------------------------------------------------------
    dim: int = 2
    """2 or 3. Fixed for the whole run."""
    res: int = 64
    """Grid cells per axis. The tank is the unit box [0, 1]^dim, so dx = 1 / res."""
    particles_per_cell: int | None = None
    """Particles seeded per fluid cell. None means 2**dim (4 in 2D, 8 in 3D)."""

    # --- Time stepping and physics ------------------------------------------------------
    dt: float = 0.005
    """Time step of one solver step, in seconds."""
    substeps: int = 2
    """Solver steps per rendered/exported frame."""
    flip_ratio: float = 0.95
    """FLIP/PIC blend in grid-to-particle: 1.0 is pure FLIP, 0.0 is pure PIC."""
    density_strength: float = 0.02
    """Density correction: fraction of a cell's extra (or missing) particles the pressure
    solve pushes out (or pulls in) per step. Keeps particles from bunching up, which would
    make the water lose volume. 0 turns it off. The push ends up in the FLIP velocities too,
    so too much (0.05 at res 64) makes still water churn; 0.01-0.02 keeps it calm."""
    gravity: float = -9.81
    """Acceleration along the vertical axis (axis 1, y up), in m/s^2."""

    # --- Filter jet -----------------------------------------------------------------------
    jet_accel: float = 0.0  # push of the filter jet in m/s^2, 0 = jet off
    jet_max_speed: float = 1.0  # stop pushing once the water there is this fast, in m/s
    jet_height: float = 0.4  # height of the jet centre, in tank units (0 = floor, 1 = top)
    jet_radius: float = 0.05  # half size of the jet box across the flow (y, and z in 3D)
    jet_length: float = 0.15  # how far from the left wall the push reaches, in tank units

    # --- Rigid body -----------------------------------------------------------------------
    body: str = "none"  # shape of the dropped body: none or sphere (box later)
    body_size: float = 0.08  # radius of the sphere, in tank units
    body_density: float = 2.0  # relative to water: 1 = like water, > 1 sinks, < 1 floats
    body_height: float = 1.0  # where the body's centre starts (0 = floor, 1 = top)
    body_force_smoothing: float = 0.0  # 0 = raw pressure force, closer to 1 = smoother
    body_max_cells_per_step: float = 1.0  # steps are split so the body moves at most this

    # --- Components ---------------------------------------------------------------------
    scene: str = "dam_break"
    solver: str = "flip"
    visualizer: str = "ggui"
    exporter: str = "none"
    output_dir: Path = field(default_factory=lambda: Path("output"))

    # --- Run control --------------------------------------------------------------------
    arch: str = "gpu"
    """Taichi backend. 'gpu' picks Metal on a Mac, CUDA on NVIDIA, otherwise Vulkan."""
    frames: int = 0
    """Number of frames to run. 0 means until the window is closed."""
    seed: int = 0
    debug: bool = False
    """Turn on Taichi's debug mode (bounds checks; slow)."""
    window_size: int = 800

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.validate()

    @property
    def ppc(self) -> int:
        return self.particles_per_cell or 2**self.dim

    @property
    def dx(self) -> float:
        return 1.0 / self.res

    @property
    def grid_shape(self) -> tuple[int, ...]:
        return (self.res,) * self.dim

    def validate(self) -> None:
        def check(cond: bool, msg: str) -> None:
            if not cond:
                raise ValueError(msg)

        check(self.dim in (2, 3), f"dim must be 2 or 3, got {self.dim}")
        check(self.res >= 4, f"res must be at least 4, got {self.res}")
        check(self.ppc >= 1, "particles_per_cell must be positive")
        check(self.dt > 0, "dt must be positive")
        check(self.substeps >= 1, "substeps must be at least 1")
        check(0.0 <= self.flip_ratio <= 1.0, "flip_ratio must be in [0, 1]")
        check(0.0 <= self.density_strength <= 1.0, "density_strength must be in [0, 1]")
        check(self.frames >= 0, "frames must be >= 0")
        check(self.arch in ARCHS, f"arch must be one of {ARCHS}")
        check(self.scene in SCENES, f"scene must be one of {SCENES}")
        check(self.solver in SOLVERS, f"solver must be one of {SOLVERS}")
        check(self.visualizer in VISUALIZERS, f"visualizer must be one of {VISUALIZERS}")
        check(self.exporter in EXPORTERS, f"exporter must be one of {EXPORTERS}")
        check(
            self.visualizer == "ggui" or self.frames > 0,
            "without the GGUI window, set --frames to a positive number so the run ends",
        )
        check(self.jet_accel >= 0, "jet_accel must be >= 0 (0 turns the jet off)")
        check(self.jet_max_speed > 0, "jet_max_speed must be positive")
        check(0.0 < self.jet_height < 1.0, "jet_height must be inside the tank, in (0, 1)")
        check(self.jet_radius > 0, "jet_radius must be positive")
        check(self.jet_length > 0, "jet_length must be positive")
        check(self.body in BODIES, f"body must be one of {BODIES}")
        check(self.body_size > 0, "body_size must be positive")
        check(self.body_density > 0, "body_density must be positive")
        check(0.0 <= self.body_force_smoothing < 1.0, "body_force_smoothing must be in [0, 1)")
        check(self.body_max_cells_per_step > 0, "body_max_cells_per_step must be positive")
        if self.body != "none":
            # the whole body must start inside the tank, not in a wall
            room = self.dx + self.body_size
            check(
                room < self.body_height,
                "body_height must keep the whole body inside the tank",
            )

    def taichi_arch(self):
        return getattr(ti, self.arch)


def build_parser() -> argparse.ArgumentParser:
    d = SimConfig()
    p = argparse.ArgumentParser(
        prog="aquaflip",
        description="Hybrid FLIP/PIC aquarium simulation (Taichi).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dim", type=int, choices=(2, 3), default=d.dim)
    p.add_argument("--res", type=int, default=d.res, help="grid cells per axis")
    p.add_argument(
        "--ppc",
        dest="particles_per_cell",
        type=int,
        default=None,
        help="particles per fluid cell (default: 2**dim)",
    )
    p.add_argument("--dt", type=float, default=d.dt)
    p.add_argument("--substeps", type=int, default=d.substeps)
    p.add_argument("--flip-ratio", type=float, default=d.flip_ratio)
    p.add_argument(
        "--density-strength",
        type=float,
        default=d.density_strength,
        help="0 = no density correction",
    )
    p.add_argument("--gravity", type=float, default=d.gravity)
    p.add_argument("--jet-accel", type=float, default=d.jet_accel, help="0 = no filter jet")
    p.add_argument("--jet-max-speed", type=float, default=d.jet_max_speed)
    p.add_argument("--jet-height", type=float, default=d.jet_height)
    p.add_argument("--jet-radius", type=float, default=d.jet_radius)
    p.add_argument("--jet-length", type=float, default=d.jet_length)
    p.add_argument("--body", choices=BODIES, default=d.body, help="none = no body")
    p.add_argument("--body-size", type=float, default=d.body_size, help="sphere radius")
    p.add_argument("--body-density", type=float, default=d.body_density, help="1 = like water")
    p.add_argument("--body-height", type=float, default=d.body_height)
    p.add_argument("--body-force-smoothing", type=float, default=d.body_force_smoothing)
    p.add_argument("--body-max-cells-per-step", type=float, default=d.body_max_cells_per_step)
    p.add_argument("--scene", choices=SCENES, default=d.scene)
    p.add_argument("--solver", choices=SOLVERS, default=d.solver)
    p.add_argument("--viz", dest="visualizer", choices=VISUALIZERS, default=d.visualizer)
    p.add_argument(
        "--no-gui",
        dest="visualizer",
        action="store_const",
        const="none",
        help="shorthand for --viz none",
    )
    p.add_argument("--export", dest="exporter", choices=EXPORTERS, default=d.exporter)
    p.add_argument("--output-dir", type=Path, default=d.output_dir)
    p.add_argument("--arch", choices=ARCHS, default=d.arch)
    p.add_argument("--frames", type=int, default=d.frames, help="0 = run until window closes")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--window-size", type=int, default=d.window_size)
    return p


def parse_args(argv: list[str] | None = None) -> SimConfig:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return SimConfig(**vars(args))
    except ValueError as e:
        parser.error(str(e))
