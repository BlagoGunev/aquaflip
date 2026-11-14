from __future__ import annotations

from typing import Protocol

from aquaflip.state import FluidState


class Exporter(Protocol):
    def write(self, state: FluidState, frame: int) -> None: ...

    def close(self) -> None: ...


class NullExporter:
    def write(self, state: FluidState, frame: int) -> None:
        pass

    def close(self) -> None:
        pass
