"""The App owns the state and the three components and runs the main loop."""

from __future__ import annotations

import time

from aquaflip.config import SimConfig
from aquaflip.export import Exporter, make_exporter
from aquaflip.scenes import make_scene
from aquaflip.sim import Solver, make_solver
from aquaflip.sim.rigid_body import RigidBody
from aquaflip.state import FluidState
from aquaflip.viz import Visualizer, make_visualizer


class App:
    def __init__(
        self,
        cfg: SimConfig,
        state: FluidState,
        solver: Solver,
        visualizer: Visualizer,
        exporter: Exporter,
    ):
        self.cfg = cfg
        self.state = state
        self.solver = solver
        self.visualizer = visualizer
        self.exporter = exporter
        self.frame = 0

    @classmethod
    def from_config(cls, cfg: SimConfig) -> App:
        """Build the app from a config. ``ti.init`` must have been called already."""
        positions = make_scene(cfg)
        state = FluidState(cfg, num_particles=len(positions))
        state.set_particles(positions)
        if cfg.body == "sphere":
            start = [0.5] * cfg.dim  # middle of the tank on x (and z)
            start[1] = cfg.body_height
            state.body = RigidBody(cfg.dim, cfg.body_size, cfg.body_density, start, cfg.dx)
        return cls(
            cfg,
            state,
            solver=make_solver(cfg, state),
            visualizer=make_visualizer(cfg, state),
            exporter=make_exporter(cfg),
        )

    def step_frame(self) -> None:
        for _ in range(self.cfg.substeps):
            self.solver.step(self.state, self.cfg.dt)

    def run(self) -> int:
        """Run until the window closes or ``cfg.frames`` frames are done. Returns frames run."""
        cfg = self.cfg
        print(
            f"[aquaflip] {cfg.dim}D, grid {'x'.join(map(str, cfg.grid_shape))}, "
            f"{self.state.num_particles} particles, viz={cfg.visualizer}, export={cfg.exporter}"
        )
        start = time.perf_counter()
        try:
            self.exporter.write(self.state, self.frame)  # frame 0 = initial condition
            while self.visualizer.render(self.state, self.frame):
                if cfg.frames and self.frame >= cfg.frames:
                    break
                self.step_frame()
                self.frame += 1
                self.exporter.write(self.state, self.frame)
        finally:
            self.visualizer.close()
            self.exporter.close()
        elapsed = time.perf_counter() - start
        fps = self.frame / elapsed if elapsed > 0 else float("inf")
        print(f"[aquaflip] {self.frame} frames in {elapsed:.2f} s ({fps:.1f} fps)")
        return self.frame
