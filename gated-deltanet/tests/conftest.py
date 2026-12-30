import os

from gdn.implementations import IMPLEMENTATIONS, get

OURS = [name for name in IMPLEMENTATIONS if name.startswith("v")]


def pytest_addoption(parser):
    parser.addoption("--impl", nargs="+", default=OURS)


def pytest_generate_tests(metafunc):
    if "run" in metafunc.fixturenames:
        names = metafunc.config.getoption("--impl")
        metafunc.parametrize("run", [get(n) for n in names], ids=names)


def pytest_sessionfinish(session):
    if os.environ.get("CHIP") == "npu":
        from gdn import npu

        if npu.note().exists():
            session.exitstatus = npu.NEEDS_SOMEONE
            print("\n" + npu.note().read_text(encoding="utf-8"))
