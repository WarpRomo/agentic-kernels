import pytest

from attention.implementations import IMPLEMENTATIONS

OURS = [name for name in IMPLEMENTATIONS if name.startswith("v")]


def pytest_addoption(parser):
    parser.addoption("--impl", nargs="+", default=OURS, choices=list(IMPLEMENTATIONS))


def pytest_generate_tests(metafunc):
    if "run" in metafunc.fixturenames:
        names = metafunc.config.getoption("--impl")
        metafunc.parametrize("run", [IMPLEMENTATIONS[n] for n in names], ids=names)


@pytest.fixture(autouse=True)
def seed():
    import torch

    torch.manual_seed(0)
