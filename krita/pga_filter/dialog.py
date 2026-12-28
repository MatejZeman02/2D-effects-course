"""The filter's dialog: a control for each parameter, a live preview and Apply, which can be stopped.

Written for PyQt6, which Krita 6 ships. Every enum is spelled in full and
exec() is used rather than exec_(), so the same file runs on PyQt5 in
Krita 5.2 too.
"""

from __future__ import annotations

import math
import time

import numpy as np

try:
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtGui import QColor, QImage, QPixmap
    from PyQt6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDialog, QDoubleSpinBox,
                                 QFormLayout, QGridLayout, QHBoxLayout, QLabel, QProgressBar,
                                 QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget)
except ImportError:
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QColor, QImage, QPixmap
    from PyQt5.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDialog, QDoubleSpinBox,
                                 QFormLayout, QGridLayout, QHBoxLayout, QLabel, QProgressBar,
                                 QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget)

from . import engine
from . import params as P
from . import pixels

PREVIEW = 420        # the longest side of the preview, in pixels
WAIT_MS = 120        # how long the controls rest before the preview is redrawn
WATCH_MS = 100       # how often a running Apply is looked at
SUFFIX = {"px": " px", "px2": " px²"}


class SliderControl(QWidget):
    """A slider with a number box beside it, whole numbers or decimals."""

    def __init__(self, param: P.Param, changed) -> None:
        super().__init__()
        self.param = param
        self.steps = max(1, round((param.maximum - param.minimum) / param.step))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, self.steps)
        if param.kind == P.WHOLE:
            self.box = QSpinBox()
        else:
            self.box = QDoubleSpinBox()
            self.box.setDecimals(min(4, max(1, 1 - math.floor(math.log10(param.step)))))
        self.box.setRange(param.minimum, param.maximum)
        self.box.setSingleStep(param.step)
        self.box.setSuffix(SUFFIX.get(param.unit, ""))
        self.box.setMinimumWidth(80)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.slider, 1)
        row.addWidget(self.box)
        self.set_value(param.default)
        self.slider.valueChanged.connect(self._from_slider)
        self.box.valueChanged.connect(self._from_box)
        self.changed = changed

    def _from_slider(self, i: int) -> None:
        self.box.blockSignals(True)
        self.box.setValue(self.param.minimum + i * self.param.step)
        self.box.blockSignals(False)
        self.changed()

    def _from_box(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(round((value - self.param.minimum) / self.param.step))
        self.slider.blockSignals(False)
        self.changed()

    def set_value(self, value) -> None:
        for widget in (self.slider, self.box):
            widget.blockSignals(True)
        self.box.setValue(value)
        self.slider.setValue(round((value - self.param.minimum) / self.param.step))
        for widget in (self.slider, self.box):
            widget.blockSignals(False)

    def value(self):
        return int(self.box.value()) if self.param.kind == P.WHOLE else float(self.box.value())


class ColourControl(QPushButton):
    """A button painted in the colour, which opens a colour picker."""

    def __init__(self, param: P.Param, changed) -> None:
        super().__init__()
        self.param = param
        self.changed = changed
        self.setMinimumWidth(80)
        self.set_value(param.default)
        self.clicked.connect(self._pick)

    def _pick(self) -> None:
        if self.param.alpha:
            colour = QColorDialog.getColor(self.colour, self, self.param.name,
                                           QColorDialog.ColorDialogOption.ShowAlphaChannel)
        else:
            colour = QColorDialog.getColor(self.colour, self, self.param.name)
        if colour.isValid():
            self.set_value(colour.getRgbF()[:4 if self.param.alpha else 3])
            self.changed()

    def set_value(self, value) -> None:
        self._value = tuple(float(v) for v in value)
        r, g, b = self._value[:3]
        a = self._value[3] if self.param.alpha else 1.0
        self.colour = QColor.fromRgbF(r, g, b, a)
        # Written as PARAMS writes it, alpha last. Qt's own name puts alpha first.
        self.setText("#" + "".join(f"{round(v * 255):02x}" for v in self._value))
        ink = "#000000" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5 else "#ffffff"
        self.setStyleSheet(f"background-color: {QColor.fromRgbF(r, g, b).name()}; color: {ink};")

    def value(self):
        return self._value


class ChoiceControl(QComboBox):
    def __init__(self, param: P.Param, changed) -> None:
        super().__init__()
        self.addItems(param.labels)
        self.currentIndexChanged.connect(lambda _: changed())

    def set_value(self, value) -> None:
        self.setCurrentText(value)

    def value(self):
        return self.currentText()


class ToggleControl(QCheckBox):
    def __init__(self, param: P.Param, changed) -> None:
        super().__init__()
        self.setChecked(param.default)
        self.toggled.connect(lambda _: changed())

    def set_value(self, value) -> None:
        self.setChecked(value)

    def value(self):
        return self.isChecked()


class MatrixControl(QWidget):
    """A square grid of number boxes, read row by row."""

    def __init__(self, param: P.Param, changed) -> None:
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(2)
        self.boxes = []
        for i in range(param.size):
            for j in range(param.size):
                box = QDoubleSpinBox()
                box.setRange(-10000.0, 10000.0)
                box.setDecimals(3)
                box.setSingleStep(0.1)
                box.setMinimumWidth(64)
                box.valueChanged.connect(lambda _: changed())
                grid.addWidget(box, i, j)
                self.boxes.append(box)
        self.size = param.size
        self.set_value(param.default)

    def set_value(self, value) -> None:
        for box, v in zip(self.boxes, np.asarray(value).ravel()):
            box.blockSignals(True)
            box.setValue(float(v))
            box.blockSignals(False)

    def value(self):
        return np.array([b.value() for b in self.boxes], dtype=np.float32).reshape(self.size, self.size)


CONTROLS = {
    P.SLIDER: SliderControl,
    P.WHOLE: SliderControl,
    P.COLOUR: ColourControl,
    P.CHOICE: ChoiceControl,
    P.TOGGLE: ToggleControl,
    P.MATRIX: MatrixControl,
}


class FilterDialog(QDialog):
    """Shows the effect on a small copy of the region while the controls move."""

    def __init__(self, effect: engine.Effect, doc, node, original: np.ndarray, parent=None) -> None:
        super().__init__(parent)
        self.effect, self.doc, self.node, self.original = effect, doc, node, original
        self.job = None                      # the engine.Job of a running Apply
        # Float layers hold linear light already, see pixels.py.
        encoded = pixels.DEPTHS[node.colorDepth()][1] is not None
        factor = pixels.shrink_factor(original, PREVIEW)
        # Each view of the preview: its picture and how many times smaller it is.
        self.views = [(pixels.downscale(original, factor, encoded), factor),
                      (pixels.centre_crop(original, PREVIEW), 1)]
        self.setWindowTitle(effect.title)

        form = QFormLayout()
        self.controls = {}
        for param in effect.spec:
            control = CONTROLS[param.kind](param, self.schedule)
            self.controls[param.name] = control
            form.addRow(param.name, control)
        if not effect.spec:
            form.addRow(QLabel("The effect has no parameters."))

        self.mode = QComboBox()
        self.mode.addItems(["Whole region, scaled down", "Centre at full size"])
        self.mode.currentIndexChanged.connect(lambda _: self.redraw())
        self.picture = QLabel()
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.picture.setMinimumSize(PREVIEW, PREVIEW)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.message.setStyleSheet("color: #d04040; font-family: monospace;")

        self.reset_button = QPushButton("Defaults")
        self.reset_button.clicked.connect(self.reset)
        self.bar = QProgressBar()
        self.status = QLabel()
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop)
        self.apply_button = QPushButton("Apply")
        self.apply_button.setDefault(True)
        self.apply_button.clicked.connect(self.apply_to_layer)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)

        side = QVBoxLayout()
        side.addLayout(form)
        side.addStretch(1)
        view = QVBoxLayout()
        view.addWidget(self.mode)
        view.addWidget(self.picture, 1)
        view.addWidget(self.note)
        view.addWidget(self.message)
        body = QHBoxLayout()
        body.addLayout(side, 1)
        body.addLayout(view)
        buttons = QHBoxLayout()
        buttons.addWidget(self.reset_button)
        buttons.addWidget(self.bar, 1)
        buttons.addWidget(self.status)
        buttons.addWidget(self.stop_button)
        buttons.addStretch(1)
        buttons.addWidget(self.apply_button)
        buttons.addWidget(close)
        layout = QVBoxLayout(self)
        layout.addLayout(body, 1)
        layout.addLayout(buttons)

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(WAIT_MS)
        self.timer.timeout.connect(self.redraw)
        self.clock = QTimer(self)
        self.clock.setInterval(WATCH_MS)
        self.clock.timeout.connect(self.watch)
        self.show_running(False)
        self.redraw()

    def values(self) -> dict:
        return {name: control.value() for name, control in self.controls.items()}

    def schedule(self) -> None:
        self.timer.start()

    def reset(self) -> None:
        for param in self.effect.spec:
            self.controls[param.name].set_value(param.default)
        self.redraw()

    def redraw(self) -> None:
        source, factor = self.views[self.mode.currentIndex()]
        self.note.setText(self.note_for(factor))
        try:
            result = engine.run(self.effect, source, P.shrink(self.effect.spec, self.values(), factor))
        except engine.EffectError as error:
            self.message.setText(str(error))
            self.apply_button.setEnabled(False)
            return
        self.message.setText("")
        self.apply_button.setEnabled(True)
        self.shown = pixels.to_display(result)
        h, w = self.shown.shape[:2]
        image = QImage(self.shown.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        self.picture.setPixmap(QPixmap.fromImage(image))

    def note_for(self, factor: int) -> str:
        """What the scaled preview does with settings in pixels, nothing for one at full size."""
        if factor == 1:
            return ""
        in_pixels = [p.name for p in self.effect.spec if p.unit]
        if in_pixels:
            return f"{factor} times smaller, and so is {', '.join(in_pixels)} in this preview."
        return f"{factor} times smaller, so a setting in pixels looks {factor} times stronger than in the layer."

    def apply_to_layer(self) -> None:
        """Starts apply() on the whole region. watch() puts the result into the layer."""
        self.timer.stop()
        self.message.setText("")
        self.job = engine.Job(self.effect, self.original, self.values())
        self.started = time.monotonic()
        self.show_running(True)
        self.clock.start()
        self.job.start()
        self.watch()

    def watch(self) -> None:
        """Moves the bar while the Job runs, and finishes the layer once it has ended."""
        job = self.job
        if job.is_alive():
            self.bar.setRange(0, 0 if job.done is None else 100)      # 0 to 0 is Qt's busy bar
            self.bar.setValue(round(100 * (job.done or 0)))
            self.status.setText(f"{time.monotonic() - self.started:.0f} s")
            return
        self.end_job()
        if job.error is None:
            try:
                engine.replace_layer(self.doc, self.node, self.original, job.result)
            except pixels.PixelError as error:
                self.message.setText(str(error))
                return
            self.accept()
        else:
            self.message.setText(str(job.error))

    def stop(self) -> None:
        self.job.stop()
        self.end_job()
        self.message.setText("Stopped. The layer has not changed.")

    def end_job(self) -> None:
        self.clock.stop()
        self.job = None
        self.show_running(False)

    def show_running(self, running: bool) -> None:
        """Swaps Apply for the bar and Stop, and holds the controls still while apply() runs."""
        for widget in (self.bar, self.status, self.stop_button):
            widget.setVisible(running)
        self.apply_button.setVisible(not running)
        for widget in (self.reset_button, self.mode, *self.controls.values()):
            widget.setEnabled(not running)

    def reject(self) -> None:
        """Close, Escape or the window's cross: a running apply() is stopped first."""
        if self.job is not None:
            self.stop()
        super().reject()
