"""The App owns the state and the three components and runs the main loop."""

from __future__ import annotations

import math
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
    def from_config(cls, cfg: SimConfig, body: RigidBody | None = None) -> App:
        """Build the app from a config. ``ti.init`` must have been called already. ``body``
        replaces the body the config asks for (tests pass a ScriptedBody)."""
        if body is None and cfg.body == "sphere":
                        # drop the ball into the jet's stream
            start = [0.5] * cfg.dim
            start[0] = 0.35  # x: just past the jet's push box
            start[1] = cfg.body_height  # drop height
            if cfg.dim == 3:
                start[2] = 0.88  # z: against the z = 1 glass, where the jet's stream runs
            body = RigidBody(cfg.dim, cfg.body_size, cfg.body_density, start, cfg.dx)
        positions = make_scene(cfg)
        if body is not None:
            # the body takes up that space: no water may start inside it (pushing it all out
            # in the first step would cram it into an over-full shell around the body)
            positions = positions[body.sdf_of_points(positions) > 0]
        state = FluidState(cfg, num_particles=len(positions))
        state.set_particles(positions)
        state.body = body  # before make_solver: the kernels are compiled with or without it
        return cls(
            cfg,
            state,
            solver=make_solver(cfg, state),
            visualizer=make_visualizer(cfg, state),
            exporter=make_exporter(cfg),
        )

    def step_frame(self) -> None:
        for _ in range(self.cfg.substeps):
            for dt in self.split_step(self.cfg.dt):
                self.solver.step(self.state, dt)

    def split_step(self, dt: float) -> list[float]:
        """Split ``dt`` into equal steps no longer than ``solver.max_body_dt`` so a
        fast body moves at most ``cfg.body_max_cells_per_step`` cells per step. Without a
        body (or a slow one) this is just ``[dt]``.

        The limit is taken once, from the body's speed and force at the start: the pieces
        are equal, not re-checked after each one (within one dt the speed barely changes,
        and the next call adapts again)."""
        limit = self.solver.max_body_dt(self.state)
        if dt <= limit:  # also the inf case: no body, or at rest with no force
            return [dt]
        n = math.ceil(dt / limit)
        return [dt / n] * n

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
