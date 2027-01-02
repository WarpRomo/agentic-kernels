import sys
from pathlib import Path

import pytest

LOOP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LOOP))
import quiet


@pytest.fixture(autouse=True)
def always_quiet(monkeypatch, tmp_path):
    """The tests don't time anything, so they don't have to wait for a quiet computer."""
    (tmp_path / "quiet").mkdir()
    (tmp_path / "quiet" / "sitecustomize.py").write_text(
        f"import sys; sys.path.insert(0, {str(LOOP)!r}); import quiet; quiet.busy = lambda: None; "
        "quiet.time = type('t', (), dict(sleep=lambda s: None, time=quiet.time.time)); sys.path.pop(0)"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "quiet"))
    monkeypatch.setattr(quiet, "busy", lambda: None)
