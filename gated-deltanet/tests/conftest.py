from gdn.implementations import IMPLEMENTATIONS, get

OURS = [name for name in IMPLEMENTATIONS if name.startswith("v")]


def pytest_addoption(parser):
    parser.addoption("--impl", nargs="+", default=OURS)


def pytest_generate_tests(metafunc):
    if "run" in metafunc.fixturenames:
        names = metafunc.config.getoption("--impl")
        metafunc.parametrize("run", [get(n) for n in names], ids=names)
