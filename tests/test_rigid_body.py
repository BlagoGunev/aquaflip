import pytest

from aquaflip.sim.rigid_body import RigidBody

DT, G = 0.005, -9.81


def make_ball(dim):
    start = [0.5] * dim
    start[1] = 0.8
    return RigidBody(dim, 0.1, 2.0, start, wall=1 / 16)


@pytest.mark.parametrize("dim", [2, 3])
def test_free_fall(dim):
    # no water: after 20 steps the speed is exactly g * t
    ball = make_ball(dim)
    for _ in range(20):
        ball.step(DT, G)
    assert ball.vel[None][1] == pytest.approx(G * 20 * DT, rel=1e-4)


@pytest.mark.parametrize("dim", [2, 3])
def test_bounces_and_rests_on_floor(dim):
    # 2 s: never goes through the floor, and ends up lying on it
    ball = make_ball(dim)
    floor = 1 / 16 + 0.1  # wall + radius
    lowest = 1.0
    for _ in range(400):
        ball.step(DT, G)
        lowest = min(lowest, ball.pos[None][1])
    assert lowest >= floor - 1e-6
    assert ball.pos[None][1] == pytest.approx(floor, abs=1e-3)
