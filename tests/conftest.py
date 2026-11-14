import pytest
import taichi as ti


@pytest.fixture(scope="session", autouse=True)
def taichi_cpu():
    """Tests run on the CPU backend so they work on every machine."""
    ti.init(arch=ti.cpu, random_seed=0, log_level=ti.WARN)
    yield
