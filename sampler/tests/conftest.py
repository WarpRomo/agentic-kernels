import pytest
import torch

from topk_topp.implementations import get


def pytest_addoption(parser):
    parser.addoption("--impl", nargs="+", default=["v0", "v1", "v2", "vllm"])


def pytest_generate_tests(metafunc):
    if "impl" in metafunc.fixturenames:
        names = metafunc.config.getoption("--impl")
        metafunc.parametrize("impl", [get(n) for n in names], ids=names)


@pytest.fixture(autouse=True)
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
