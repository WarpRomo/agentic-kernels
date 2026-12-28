import pytest
import torch

from agent_kernels.implementations import IMPLEMENTATIONS


def pytest_addoption(parser):
    parser.addoption("--impl", default="v0,vllm", help="comma-separated names")


def pytest_generate_tests(metafunc):
    if "impl" in metafunc.fixturenames:
        names = metafunc.config.getoption("--impl").split(",")
        metafunc.parametrize("impl", [IMPLEMENTATIONS[n] for n in names], ids=names)


@pytest.fixture(autouse=True)
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
