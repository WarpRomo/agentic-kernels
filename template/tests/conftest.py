import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from job.run import Kernel


def pytest_addoption(parser):
    parser.addoption("--impl", nargs="+", default=[str(ROOT / "kernels/cpu/v0_plain.cpp")])


def pytest_generate_tests(metafunc):
    if "run" in metafunc.fixturenames:
        names = metafunc.config.getoption("--impl")
        metafunc.parametrize("run", [Kernel(n) for n in names], ids=names)
