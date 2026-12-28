"""The Job that runs apply() on its own thread, in plain Python: python -m pytest krita/tests"""

import importlib
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def engine(monkeypatch):
    """pga_filter.engine without the package's __init__.py, which needs Krita."""
    package = types.ModuleType("pga_filter")
    package.__path__ = [str(Path(__file__).resolve().parent.parent / "pga_filter")]
    monkeypatch.setitem(sys.modules, "pga_filter", package)
    for name in ("engine", "effect", "params", "pixels"):
        monkeypatch.delitem(sys.modules, f"pga_filter.{name}", raising=False)
    return importlib.import_module("pga_filter.engine")


IMG = np.zeros((4, 4, 4), dtype=np.float32)


def job_of(engine, apply):
    job = engine.Job(engine.Effect("Test", [], apply), IMG, {})
    job.start()
    return job


def test_a_job_returns_what_apply_returned(engine):
    job = job_of(engine, lambda img: img + 1)
    job.join(5)
    assert job.error is None and job.result.max() == 1.0


def test_a_job_keeps_the_traceback_of_a_failed_apply(engine):
    job = job_of(engine, lambda img: img / undefined)  # noqa: F821
    job.join(5)
    assert job.result is None and "NameError" in str(job.error)


def test_stop_ends_a_loop_that_catches_every_exception(engine):
    def stubborn(img):
        while True:
            try:
                img = img + 1
            except Exception:
                pass

    job = job_of(engine, stubborn)
    time.sleep(0.05)
    assert job.is_alive()
    job.stop()
    job.join(5)
    assert not job.is_alive() and job.result is None


def test_progress_reaches_the_job_and_does_nothing_outside_one(engine):
    def halfway(img):
        engine.progress(0.5)
        return img

    halfway(IMG)
    job = job_of(engine, halfway)
    job.join(5)
    assert job.done == 0.5


def test_load_puts_the_dialogs_progress_in_place_of_the_effects(engine, tmp_path):
    (tmp_path / "effect.py").write_text(
        "TITLE = 'T'\nPARAMS = {'r': (4, 1, 8)}\nUNITS = {'r': 'px'}\n"
        "def progress(done):\n    pass\n"
        "def apply(img, r):\n    progress(1)\n    return img\n")
    sys.modules["pga_filter"].__path__.insert(0, str(tmp_path))
    effect = engine.load()
    assert effect.spec[0].unit == "px"
    job = engine.Job(effect, IMG, {"r": 4})
    job.start()
    job.join(5)
    assert job.done == 1.0 and job.error is None
