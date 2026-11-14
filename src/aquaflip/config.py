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
SCENES = ("dam_break",)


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
    gravity: float = -9.81
    """Acceleration along the vertical axis (axis 1, y up), in m/s^2."""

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
    p.add_argument("--gravity", type=float, default=d.gravity)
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
