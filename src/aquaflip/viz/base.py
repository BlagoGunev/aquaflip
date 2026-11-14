from __future__ import annotations

from typing import Protocol

from aquaflip.state import FluidState


class Visualizer(Protocol):
    def render(self, state: FluidState, frame: int) -> bool:
        """Draw one frame. Return False when the user closed the viewer and the run should end."""
        ...

    def close(self) -> None: ...


class NullVisualizer:
    """No viewer: headless runs (the frame count ends the loop)."""

    def render(self, state: FluidState, frame: int) -> bool:
        return True

    def close(self) -> None:
        pass
