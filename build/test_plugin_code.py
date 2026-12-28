"""What the lessons' NumPy code for the plugin promises beside its pictures.

    python3 -m pytest build/test_plugin_code.py
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

BUILD = Path(__file__).resolve().parent
sys.path[:0] = [str(BUILD), str(BUILD.parent / "krita" / "pga_filter")]

import params  # noqa: E402


def space_of(source):
    space = {"np": np}
    exec(source, space)
    return space


@pytest.mark.parametrize("name, blur", [("lesson_03_notebook", "SOLUTION_BLUR_NP"), ("lesson_05_notebook", "HELPERS_NP"),
                                        ("lesson_06_notebook", "HELPERS_NP")])
def test_blur_is_a_convolution_and_not_a_correlation(name, blur):
    """With a lopsided kernel in the Gaussian's place a bright pixel spreads the way the kernel points."""
    space = space_of(getattr(importlib.import_module(name), blur))
    kernel = np.array([0.0, 0.0, 0.5, 0.3, 0.2])
    space["gaussian_1d"] = lambda sigma: kernel
    dot = np.zeros((9, 9, 1))
    dot[4, 4] = 1.0
    out = space["blur"](dot, 1.0)[..., 0]
    assert out[2:7, 2:7] == pytest.approx(np.outer(kernel, kernel))


@pytest.mark.parametrize("name", ["lesson_03_notebook", "lesson_04_notebook", "lesson_05_notebook"])
def test_the_units_name_sliders_of_the_same_lesson(name):
    space = space_of(importlib.import_module(name).PARAMS_NP)
    spec = params.parse(space["PARAMS"], space["UNITS"])
    assert {p.name: p.unit for p in spec if p.unit} == space["UNITS"]
