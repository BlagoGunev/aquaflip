"""Entry point: ``uv run aquaflip [options]`` or ``uv run python -m aquaflip [options]``."""

from __future__ import annotations

import taichi as ti

from aquaflip.app import App
from aquaflip.config import parse_args


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)  # all selectors are fixed here, before Taichi starts
    ti.init(arch=cfg.taichi_arch(), debug=cfg.debug, random_seed=cfg.seed)
    App.from_config(cfg).run()


if __name__ == "__main__":
    main()
