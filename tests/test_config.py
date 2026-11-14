import pytest

from aquaflip.config import SimConfig, parse_args


def test_defaults():
    cfg = parse_args([])
    assert cfg.dim == 2
    assert cfg.ppc == 4
    assert cfg.grid_shape == (64, 64)


def test_3d_flags():
    cfg = parse_args(["--dim", "3", "--res", "32", "--no-gui", "--frames", "5"])
    assert cfg.dim == 3
    assert cfg.ppc == 8
    assert cfg.grid_shape == (32, 32, 32)
    assert cfg.visualizer == "none"
    assert cfg.dx == pytest.approx(1 / 32)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 4},
        {"flip_ratio": 1.5},
        {"dt": 0.0},
        {"visualizer": "none", "frames": 0},  # headless runs need an end
    ],
)
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        SimConfig(**kwargs)


def test_cli_rejects_invalid():
    with pytest.raises(SystemExit):
        parse_args(["--no-gui"])
