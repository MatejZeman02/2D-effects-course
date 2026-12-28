"""Loads the student's effect and runs it on a layer, with no Qt in sight.

The effect lives in effect.py: TITLE, PARAMS and apply(img, **params). It is
loaded again every time the filter opens, so an edit to effect.py shows up
without restarting Krita. A mistake in it becomes an EffectError whose text
is the traceback, which the dialog shows instead of crashing.

A large picture can take a minute, so the dialog runs apply() as a Job, on a
thread of its own. Krita's window stays alive meanwhile and the Job can be
stopped. An apply() that knows how far it is may say so. When effect.py has a
function progress(done), it is replaced by one that moves the dialog's bar:

    def progress(done):       # 0 to 1, does nothing in the notebook
        pass
"""

from __future__ import annotations

import ctypes
import importlib
import threading
import traceback
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import params as P
from . import pixels


class EffectError(RuntimeError):
    """effect.py could not be loaded, or apply() failed."""


@dataclass
class Effect:
    title: str
    spec: list[P.Param]
    apply: Callable[..., np.ndarray]


def load() -> Effect:
    """effect.py, loaded fresh, its PARAMS already read into widgets."""
    try:
        from . import effect
        effect = importlib.reload(effect)
    except Exception:
        raise EffectError("effect.py cannot be loaded:\n\n" + traceback.format_exc(limit=-3)) from None
    apply = getattr(effect, "apply", None)
    if not callable(apply):
        raise EffectError("effect.py has no function apply(img, ...).")
    if callable(getattr(effect, "progress", None)):
        effect.progress = progress
    try:
        spec = P.parse(getattr(effect, "PARAMS", {}), getattr(effect, "UNITS", {}))
    except P.ParamError as error:
        raise EffectError(f"PARAMS or UNITS in effect.py:\n\n{error}") from None
    return Effect(getattr(effect, "TITLE", "Filtr"), spec, apply)


def run(effect: Effect, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
    """apply() on a copy of *img*, its result checked. Raises EffectError with the traceback."""
    try:
        result = effect.apply(img.copy(), **values)
    except Exception:
        raise EffectError("apply() raised an error:\n\n" + traceback.format_exc(limit=-3)) from None
    try:
        return pixels.check_result(result, img.shape)
    except pixels.PixelError as error:
        raise EffectError(str(error)) from None


class Stopped(BaseException):
    """Ends a Job. Not an Exception, so an `except Exception` in effect.py cannot swallow it."""


class Job(threading.Thread):
    """run() on a thread of its own. It calls nothing of Krita, whose Python API belongs to the main thread.

    When the thread has ended, *result* holds the filtered picture or *error* says why there is none.
    """

    def __init__(self, effect: Effect, img: np.ndarray, values: dict[str, Any]) -> None:
        super().__init__(daemon=True)
        self.effect, self.img, self.values = effect, img, values
        self.done: float | None = None      # 0 to 1, None until apply() calls progress()
        self.result: np.ndarray | None = None
        self.error: EffectError | None = EffectError("apply() ended without returning.")

    def run(self) -> None:
        try:
            self.result = run(self.effect, self.img, self.values)
            self.error = None
        except EffectError as error:
            self.error = error
        except Stopped:
            pass

    def stop(self) -> None:
        """Raises Stopped inside apply() at its next step in Python. A NumPy call already running
        finishes first, so the caller should not wait for the thread, only forget its result."""
        if self.is_alive():
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(self.ident), ctypes.py_object(Stopped))


def progress(done: float) -> None:
    """Stands in for effect.py's own progress(): notes how far the Job that calls it is."""
    job = threading.current_thread()
    if isinstance(job, Job):
        job.done = min(1.0, max(0.0, float(done)))


def apply_to_layer(doc, node, effect: Effect, values: dict[str, Any]):
    """Filters the selection, or the canvas, of *node* in one go and returns the layer that replaced it."""
    original = pixels.read_layer(node, *pixels.region(doc))
    return replace_layer(doc, node, original, run(effect, original, values))


def replace_layer(doc, node, original: np.ndarray, result: np.ndarray):
    """Puts *result* in the place of *original*, the region of *node*, and returns the new layer.

    Writing pixels through Krita's Python API leaves no undo step, but adding
    and removing a layer does. So the result goes into a copy of the layer,
    the copy is added above it and the original is removed. Ctrl+Z twice puts
    the original back.
    """
    x, y, w, h = pixels.region(doc)
    final = pixels.blend(original, result, pixels.selection_mask(doc, x, y, w, h))
    copy = node.duplicate()
    copy.setName(node.name())
    pixels.write_layer(copy, final, x, y)
    node.parentNode().addChildNode(copy, node)
    node.remove()
    doc.setActiveNode(copy)
    doc.refreshProjection()
    return copy
