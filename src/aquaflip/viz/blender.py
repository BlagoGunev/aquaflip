"""Blender output: one binary PLY point cloud per frame.

Blender can't run inside this process (bpy has no Python 3.12
build), so render() writes files Blender imports:
<output_dir>/blender/frame_00000.ply, frame_00001.ply, ...

Axes: sim is y-up, Blender is z-up, so (x, y, z)_sim is written
as (x, -z, y). 2D runs get z = 0 before the swap.

Open in Blender 4.2+ with the add-on scripts/aquaflip_blender_addon.py
(File > Import > AquaFLIP particles): it plays the whole sequence.
A run with a ball also writes "comment body x y z radius" in each
header, which the add-on turns into a sphere.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aquaflip.config import SimConfig
from aquaflip.state import FluidState


# (N, 2|3) sim positions (y-up) -> (N, 3) Blender positions (z-up)
def to_blender_axes(pos: np.ndarray) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float32)
    if pos.shape[1] == 2:  # 2D: put the points on the z = 0 plane
        pos = np.column_stack([pos, np.zeros(len(pos), np.float32)])
    x, y, z = pos.T
    return np.column_stack([x, -z, y])  # keeps the axes right-handed


# Write (N, 3) points as a binary little-endian PLY (vertices only)
# comments go in the header (the ball); Blender's own PLY import skips them
def write_ply(path: Path, points: np.ndarray, comments: list[str] | None = None) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        + "".join(f"comment {c}\n" for c in comments or [])
        + f"element vertex {len(points)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(np.ascontiguousarray(points, dtype="<f4").tobytes())


class BlenderVisualizer:
    def __init__(self, cfg: SimConfig, state: FluidState):
        # own subfolder, so it doesn't mix with the NPZ exporter's files
        self.dir = cfg.output_dir / "blender"
        self.dir.mkdir(parents=True, exist_ok=True)

    def render(self, state: FluidState, frame: int) -> bool:
        points = to_blender_axes(state.positions())
        comments = []
        if state.body is not None:
            # the ball as "body x y z radius", in the same Blender axes as the water
            x, y, z = to_blender_axes(state.body.pos.to_numpy()[None])[0]
            comments.append(f"body {x:.6f} {y:.6f} {z:.6f} {state.body.radius:.6f}")
        write_ply(self.dir / f"frame_{frame:05d}.ply", points, comments)
        return True  # never asks to stop; the run ends via --frames

    def close(self) -> None:
        pass
