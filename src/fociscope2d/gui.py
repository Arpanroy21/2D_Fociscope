"""PySide6 desktop window: a thin layer over :func:`fociscope2d.analyze_image` and :func:`fociscope2d.analyze_batch`.

The window holds no analysis logic. It turns widget state into a :class:`~fociscope2d.params.Params`
(:meth:`MainWindow.params`), sets widgets from one (:meth:`MainWindow.set_params`), and runs the
library in a worker thread. Install with ``pip install 'fociscope2d[gui]'`` and start with ``fociscope2d gui``.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from fociscope2d.errors import FociscopeError, ParameterError
from fociscope2d.params import Params

log = logging.getLogger(__name__)

REGION_TEXT = {"cell": "The whole cell (cell boundaries on the phase picture)",
               "nucleus": "The nucleus only (nucleus boundaries on the DAPI picture)",
               "both": "Nucleus and cytoplasm (both boundaries)"}
REGION_COUNT_IN = {"cell": ("cell",), "nucleus": ("nucleus",), "both": ("nucleus", "cytoplasm")}
NUCLEUS_ONLY = "Nucleus only (no phase channel assigned)"
FILE_FILTER = "Images (*.tif *.tiff *.czi *.lif *.nd2);;All files (*)"

# parameters that have their own widget; every other leaf parameter appears under Advanced
MAIN_FIELDS = {
    "detection.diameter_min_um", "detection.diameter_max_um", "detection.snr_min",
    "cells.method", "nucleus.method", "nucleus.drop_border", "cells.drop_border",
}
SECTIONS = ("nucleus", "cells", "detection", "output", "performance")
TOP_ADVANCED = ("series", "axes")
HEADER = ("<span style='font-size: 20pt; font-weight: 600;'>2D_Fociscope</span><br>"
          "Per-cell foci quantification in nucleus and cytoplasm from 2D fluorescence images.<br>"
          "<span style='color: gray;'>&copy; 2026 Arpan Roy</span>")
RED = "background-color: #f4c7c3;"


def advanced_fields() -> list[str]:
    """Dotted names of the parameters shown as text fields under Advanced."""
    p = Params()
    names = list(TOP_ADVANCED)
    for sec in SECTIONS:
        names += [f"{sec}.{f.name}" for f in dataclasses.fields(getattr(p, sec))]
    return [n for n in names if n not in MAIN_FIELDS]


def value_text(value: Any) -> str:
    """Text form of a parameter value that :meth:`Params.set_value` reads back unchanged."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (tuple, list)):
        return ",".join(str(v) for v in value)
    return str(value)


def get_dotted(p: Params, dotted: str) -> Any:
    obj: Any = p
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


# ---------------------------------------------------------------------------------------------- threading
class _Worker(QThread):
    """Runs one callable off the GUI thread."""

    done = Signal(object)
    failed = Signal(str)
    progress = Signal(int, int, str)

    def __init__(self, fn: Callable[[_Worker], Any]) -> None:
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        try:
            self.done.emit(self._fn(self))
        except FociscopeError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - shown to the user, full traceback in the log
            log.exception("unexpected error")
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class _LogSignal(QObject):
    line = Signal(str)


class QtLogHandler(logging.Handler):
    """Sends fociscope2d log records to the log pane (thread-safe through a queued signal)."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.signal = _LogSignal()
        self.setFormatter(logging.Formatter("%(levelname)s  %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        self.signal.line.emit(self.format(record))


class ImageView(QLabel):
    """Shows an RGB(A) array scaled to the available space, keeping its aspect ratio."""

    def __init__(self) -> None:
        super().__init__("Preview shows here")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(300, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._pix: QPixmap | None = None

    def set_array(self, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr)
        h, w, c = arr.shape
        fmt = QImage.Format.Format_RGBA8888 if c == 4 else QImage.Format.Format_RGB888
        self._pix = QPixmap.fromImage(QImage(arr.data, w, h, c * w, fmt).copy())
        self._rescale()

    def show_text(self, text: str) -> None:
        """Replace the picture by a message."""
        self._pix = None
        self.clear()
        self.setText(text)

    def set_file(self, path: Path) -> bool:
        """Show a picture file; False if it cannot be read."""
        pix = QPixmap(str(path))
        if pix.isNull():
            return False
        self._pix = pix
        self._rescale()
        return True

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt name
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pix is not None:
            self.setPixmap(self._pix.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation))


# ---------------------------------------------------------------------------------------------- window
class MainWindow(QMainWindow):
    """The fociscope2d window. All analysis goes through the public API."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("2D_Fociscope")
        self.resize(1400, 900)
        self.meta: dict[str, Any] | None = None
        self._worker: _Worker | None = None
        self._cancel = False
        self._preview: Any = None
        self._overlay_cache: dict[str, np.ndarray] = {}
        self._batch_pictures: dict[str, Path] = {}
        self._input_pictures: dict[str, np.ndarray] = {}
        self._input_cache: dict[tuple, dict[str, np.ndarray]] = {}
        self._labels: list[str] = []  # separate files: what tells the channels apart
        self._single: Any = None  # separate files with no naming pattern: the one image they make
        self._mode_chosen = False  # the user picked how the images are saved

        controls = QWidget()
        col = QVBoxLayout(controls)
        col.addWidget(self._header())
        col.addWidget(self._files_box())
        col.addWidget(self._channels_box())
        col.addWidget(self._count_box())
        col.addWidget(self._params_box())
        col.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        # wide enough for the controls plus the up-and-down scrollbar of a short window
        bar = scroll.verticalScrollBar().sizeHint().width()
        scroll.setMinimumWidth(max(460, controls.minimumSizeHint().width() + bar + 4))

        left = QWidget()
        lcol = QVBoxLayout(left)
        lcol.setContentsMargins(0, 0, 0, 0)
        lcol.addWidget(scroll, 1)
        buttons = QHBoxLayout()
        self.preview_btn = QPushButton("Preview selected image")
        self.run_btn = QPushButton("Run batch")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.preview_btn.clicked.connect(self.start_preview)
        self.run_btn.clicked.connect(self.start_batch)
        self.cancel_btn.clicked.connect(self._request_cancel)
        for b in (self.preview_btn, self.run_btn, self.cancel_btn):
            buttons.addWidget(b)
        lcol.addLayout(buttons)
        self.progress = QProgressBar()
        self.progress.setFormat("%v / %m images")
        self.progress.setValue(0)
        lcol.addWidget(self.progress)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self._preview_pane())
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)

        self._log_handler = QtLogHandler()
        self._log_handler.signal.line.connect(self.log_view.appendPlainText)
        lib = logging.getLogger("fociscope2d")
        lib.addHandler(self._log_handler)
        if lib.getEffectiveLevel() > logging.INFO:
            lib.setLevel(logging.INFO)
        self.set_params(Params())

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt name
        logging.getLogger("fociscope2d").removeHandler(self._log_handler)
        if self._worker is not None and self._worker.isRunning():
            self._cancel = True
            self._worker.wait()
        super().closeEvent(event)

    # ------------------------------------------------------------------ sections
    def _header(self) -> QLabel:
        label = QLabel(HEADER)
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.RichText)
        return label

    def _files_box(self) -> QGroupBox:
        box = QGroupBox("1  Files")
        lay = QVBoxLayout(box)
        row = QHBoxLayout()
        add_files, add_folder, remove = QPushButton("Add files..."), QPushButton("Add folder..."), QPushButton("Remove")
        add_files.clicked.connect(self._pick_files)
        add_folder.setToolTip("Adds every supported image in the folder and its subfolders")
        add_folder.clicked.connect(self._pick_folder)
        remove.clicked.connect(self._remove_selected)
        for b in (add_files, add_folder, remove):
            row.addWidget(b)
        lay.addLayout(row)
        self.file_list = QListWidget()
        self.file_list.itemSelectionChanged.connect(self._selection_changed)
        self.file_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.file_list.setMaximumHeight(110)
        lay.addWidget(self.file_list)
        out = QHBoxLayout()
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("output folder")
        self.out_edit.textChanged.connect(self._update_state)
        browse = QPushButton("Output folder...")
        browse.clicked.connect(self._pick_out)
        out.addWidget(self.out_edit, 1)
        out.addWidget(browse)
        lay.addLayout(out)
        return box

    def _channels_box(self) -> QGroupBox:
        box = QGroupBox("2  Channels")
        form = QFormLayout(box)
        form.addRow(QLabel("How are your images saved?"))
        self.one_file = QRadioButton("One file holds all the colours")
        self.separate = QRadioButton("Each colour is its own file")
        self.one_file.setChecked(True)
        for button in (self.one_file, self.separate):
            button.clicked.connect(self._pick_mode)
            form.addRow(button)
        self.files_status = QLabel("")
        self.files_status.setWordWrap(True)
        self.files_status.setStyleSheet("color: #1a5fb4;")
        form.addRow(self.files_status)
        self.dapi_combo = QComboBox()
        self.dapi_combo.setPlaceholderText("choose...")
        self.foci_list = QListWidget()
        self.foci_list.setMaximumHeight(60)
        self.phase_combo = QComboBox()
        self.dapi_combo.currentIndexChanged.connect(self._update_state)
        self.foci_list.itemChanged.connect(self._update_state)
        self.phase_combo.currentIndexChanged.connect(self._update_state)
        form.addRow("Nuclei (DAPI)", self.dapi_combo)
        form.addRow("Foci (tick)", self.foci_list)
        form.addRow("Phase (optional)", self.phase_combo)
        size = QHBoxLayout()
        self.pixel_edits = [QLineEdit() for _ in range(2)]
        for axis, e in zip("yx", self.pixel_edits, strict=True):
            e.setPlaceholderText(axis)
            e.textChanged.connect(self._update_state)
            size.addWidget(QLabel(axis))
            size.addWidget(e)
        form.addRow("Pixel size (um)", size)
        self.meta_label = QLabel("Add your images first (box 1).")
        self.meta_label.setWordWrap(True)
        form.addRow(self.meta_label)
        return box

    def _pick_mode(self) -> None:
        self._mode_chosen = True
        self._reload_meta()
        self._update_state()

    def _count_box(self) -> QGroupBox:
        box = QGroupBox("3  Outlines and counting")
        lay = QVBoxLayout(box)
        self.nucleus_only_label = QLabel(NUCLEUS_ONLY)
        lay.addWidget(self.nucleus_only_label)
        self.count_widget = QWidget()
        count = QVBoxLayout(self.count_widget)
        count.setContentsMargins(0, 0, 0, 0)
        count.addWidget(QLabel("Count foci in:"))
        self.region_radios: dict[str, QRadioButton] = {}
        self.region_group = QButtonGroup(self)
        for key, text in REGION_TEXT.items():
            radio = QRadioButton(text)
            radio.toggled.connect(self._update_state)
            self.region_group.addButton(radio)
            self.region_radios[key] = radio
            count.addWidget(radio)
        self.outside_box = QCheckBox("Also count spots outside the cells (a quality check)")
        self.outside_box.toggled.connect(self._update_state)
        count.addWidget(self.outside_box)
        self.count_hint = QLabel("Choose where to count.")
        self.count_hint.setStyleSheet("color: #b0302a;")
        count.addWidget(self.count_hint)
        lay.addWidget(self.count_widget)
        self.boundary_widget = QWidget()
        choose = QVBoxLayout(self.boundary_widget)
        choose.setContentsMargins(0, 0, 0, 0)
        choose.addWidget(QLabel("How should the cell boundaries be found?"))
        self.auto_cells = QRadioButton("Find them automatically")
        self.draw_cells = QRadioButton("I draw them myself")
        # their own group, so that they do not clear the file-type buttons in box 2
        self.boundary_group = QButtonGroup(self)
        for button in (self.auto_cells, self.draw_cells):
            self.boundary_group.addButton(button)
            button.toggled.connect(self._update_state)
            choose.addWidget(button)
        self.draw_btn = QPushButton("Draw cell boundaries...")
        self.draw_btn.clicked.connect(lambda: self.draw_selected("cells"))
        choose.addWidget(self.draw_btn)
        self.drawn_label = QLabel("")
        self.drawn_label.setWordWrap(True)
        choose.addWidget(self.drawn_label)
        lay.addWidget(self.boundary_widget)
        self.nucleus_widget = QWidget()
        nuc = QVBoxLayout(self.nucleus_widget)
        nuc.setContentsMargins(0, 0, 0, 0)
        nuc.addWidget(QLabel("How should the nucleus boundaries be found?"))
        self.auto_nuclei = QRadioButton("Find them from the DAPI channel")
        self.draw_nuclei = QRadioButton("I draw them myself (on the DAPI channel)")
        self.auto_nuclei.setChecked(True)
        self.nucleus_group = QButtonGroup(self)
        for button in (self.auto_nuclei, self.draw_nuclei):
            self.nucleus_group.addButton(button)
            button.toggled.connect(self._update_state)
            nuc.addWidget(button)
        self.draw_nuc_btn = QPushButton("Draw nucleus boundaries...")
        self.draw_nuc_btn.clicked.connect(lambda: self.draw_selected("nuclei"))
        nuc.addWidget(self.draw_nuc_btn)
        self.drawn_nuc_label = QLabel("")
        self.drawn_nuc_label.setWordWrap(True)
        nuc.addWidget(self.drawn_nuc_label)
        lay.addWidget(self.nucleus_widget)
        hint = QLabel("The program takes your images one after another when you draw, and you can skip an image. "
                      "With the whole cell chosen, nuclei are still found from DAPI to match them to the cells.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray;")
        lay.addWidget(hint)
        return box

    def region(self) -> str | None:
        """"cell", "nucleus" or "both"; "nucleus" when there is no phase channel; None if not chosen yet."""
        if self.phase_combo.currentData() is None:
            return "nucleus"
        return next((k for k, r in self.region_radios.items() if r.isChecked()), None)

    def _params_box(self) -> QGroupBox:
        box = QGroupBox("4  Parameters")
        lay = QVBoxLayout(box)
        grid = QGridLayout()

        def spin(lo: float, hi: float, step: float, decimals: int = 2) -> QDoubleSpinBox:
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(decimals)
            return s

        self.dmin, self.dmax = spin(0.05, 20, 0.05), spin(0.05, 20, 0.05)
        self.snr = spin(0.5, 50, 0.25)
        self.cell_method = QComboBox()
        self.cell_method.addItems(["classical", "cellpose"])
        self.drop_nuc = QCheckBox("Drop nuclei touching the image edge")
        self.drop_cell = QCheckBox("Drop cells touching the image edge")
        rows = [("Focus diameter min (um)", self.dmin), ("Focus diameter max (um)", self.dmax),
                ("SNR threshold", self.snr), ("Cell method", self.cell_method)]
        for i, (text, w) in enumerate(rows):
            grid.addWidget(QLabel(text), i // 2, (i % 2) * 2)
            grid.addWidget(w, i // 2, (i % 2) * 2 + 1)
        lay.addLayout(grid)
        lay.addWidget(self.drop_nuc)
        lay.addWidget(self.drop_cell)

        toggle = QToolButton()
        toggle.setText("Advanced")
        toggle.setCheckable(True)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced = QWidget()
        adv = QFormLayout(self.advanced)
        self.adv_edits: dict[str, QLineEdit] = {}
        for name in advanced_fields():
            e = QLineEdit()
            e.textChanged.connect(self._update_state)
            self.adv_edits[name] = e
            adv.addRow(name, e)
        for name in TOP_ADVANCED:
            self.adv_edits[name].editingFinished.connect(self._reload_meta)
        self.advanced.setVisible(False)

        def flip(on: bool) -> None:
            toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
            self.advanced.setVisible(on)

        toggle.toggled.connect(flip)
        self.advanced_toggle = toggle
        lay.addWidget(toggle)
        lay.addWidget(self.advanced)
        return box

    def _preview_pane(self) -> QWidget:
        pane = QSplitter(Qt.Orientation.Vertical)
        top = QWidget()
        lay = QVBoxLayout(top)
        row = QHBoxLayout()
        row.addWidget(QLabel("Channel"))
        self.preview_channel = QComboBox()
        self.preview_channel.setMinimumWidth(240)
        self.preview_channel.currentIndexChanged.connect(self._show_overlay)
        row.addWidget(self.preview_channel)
        row.addStretch(1)
        lay.addLayout(row)
        self.view = ImageView()
        lay.addWidget(self.view, 1)
        self.counts = QTableWidget()
        self.counts.setMaximumHeight(220)
        lay.addWidget(self.counts)
        pane.addWidget(top)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        pane.addWidget(self.log_view)
        pane.setStretchFactor(0, 4)
        pane.setStretchFactor(1, 1)
        return pane

    # ------------------------------------------------------------------ files and metadata
    def _pick_files(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(self, "Add images", "", FILE_FILTER)
        self.add_paths([Path(n) for n in names])

    def _pick_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Add a folder of images")
        if folder:
            from fociscope2d.pipeline import find_images

            try:
                self.add_paths(find_images(folder))
            except FociscopeError as exc:
                QMessageBox.warning(self, "fociscope2d", str(exc))

    def _pick_out(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Output folder", self.out_edit.text())
        if folder:
            self.out_edit.setText(folder)

    def _remove_selected(self) -> None:
        for item in self.file_list.selectedItems():
            self.file_list.takeItem(self.file_list.row(item))
        if self.file_list.count() == 0:
            self.meta = None
            self._labels, self._single, self._mode_chosen = [], None, False
            self.one_file.setChecked(True)
            self.files_status.setText("")
            self.meta_label.setText("Add your images first (box 1).")
            self._fill_channels()
        else:
            self._reload_meta()
        self._update_state()
        self._show_input()

    def paths(self) -> list[Path]:
        return [Path(self.file_list.item(i).text()) for i in range(self.file_list.count())]

    def _selection_changed(self) -> None:
        if hasattr(self, "run_btn"):
            self._update_state()
            self._show_input()

    def _input_pictures_of(self, path: Path) -> dict[str, np.ndarray]:
        """Pictures of an added file for the preview pane: all channels together, then each channel."""
        from fociscope2d.io import read_image

        series = int(self.adv_edits["series"].text() or 0)
        axes = self.adv_edits["axes"].text().strip() or None
        key = (str(path), series, axes)
        if key not in self._input_cache:
            image = read_image(path, series=series, axes=axes)
            step = max(1, -(-max(image.data.shape[-2:]) // 1400))
            names = list(image.channel_names)
            planes, tints = [], []
            for i in range(len(image.data)):
                plane = np.asarray(image.channel(i))[::step, ::step]
                lo, hi = np.percentile(plane, (0.5, 99.7))
                planes.append(np.clip((plane - lo) / max(hi - lo, 1e-9), 0, 1))
                name = (names[i] if i < len(names) else "").lower()
                tints.append("grey" if any(w in name for w in ("phase", "brightfield", "dic", "trans")) else
                             "blue" if any(w in name for w in ("dapi", "hoechst")) else "colour")
            colours = iter([(1.0, 0.2, 0.15), (0.2, 1.0, 0.3), (1.0, 0.8, 0.1)])
            tint_rgb = {"grey": (1.0, 1.0, 1.0), "blue": (0.2, 0.45, 1.0)}
            rgbs = [np.array(tint_rgb.get(t) or next(colours, (1.0, 1.0, 1.0)), np.float32) for t in tints]
            single = {}
            for i, plane in enumerate(planes):
                label = f"Channel {i + 1}" + (f": {names[i]}" if i < len(names) and names[i] else "")
                single[label] = (np.repeat(plane[..., None], 3, axis=2) * 255).astype(np.uint8)
            base = np.zeros((*planes[0].shape, 3), np.float32)
            for plane, t in zip(planes, tints, strict=True):
                if t == "grey":
                    base += plane[..., None] * 0.55
            for plane, rgb, t in zip(planes, rgbs, tints, strict=True):
                if t != "grey":
                    base += plane[..., None] * rgb
            self._input_cache[key] = {"All channels": (np.clip(base, 0, 1) * 255).astype(np.uint8), **single}
        return self._input_cache[key]

    def _show_input(self) -> None:
        """Show the selected (or first) added file in the preview pane, before anything is run."""
        if not self.paths():
            self._preview, self._batch_pictures, self._input_pictures = None, {}, {}
            self.view.show_text("Preview shows here")
            return
        try:
            pictures = self._input_pictures_of(self._selected_path())
        except (FociscopeError, ValueError, OSError) as exc:
            self.view.show_text(f"This file cannot be shown: {exc}")
            return
        self._preview, self._batch_pictures, self._input_pictures = None, {}, pictures
        self._overlay_cache.clear()
        self.counts.clear()
        self.counts.setRowCount(0)
        self.counts.setColumnCount(0)
        self.preview_channel.blockSignals(True)
        self.preview_channel.clear()
        self.preview_channel.addItems(list(pictures))
        self.preview_channel.blockSignals(False)
        self._show_overlay()

    def add_paths(self, paths: list[Path]) -> None:
        """Add images to the list; the first image sets the channel choices."""
        known = {str(p) for p in self.paths()}
        first = not known
        for p in paths:
            if str(p) not in known:
                self.file_list.addItem(str(p))
                known.add(str(p))
        if first and paths and not self.out_edit.text():
            self.out_edit.setText(str(Path(paths[0]).parent))
        if paths:
            self._reload_meta()
        self._update_state()
        if paths:
            self._show_input()

    def _reload_meta(self) -> None:
        """Read what channels the listed files offer, keeping the choices already made."""
        paths = self.paths()
        if not paths:
            return
        from fociscope2d.io import read_metadata

        keep = self.params(strict=False)
        answered = (self.auto_cells.isChecked(), self.draw_cells.isChecked())
        self.meta, self._labels, self._single = None, [], None
        problem = ""
        try:
            series = int(self.adv_edits["series"].text() or 0)
            axes = self.adv_edits["axes"].text().strip() or None
            several = self._file_with_several_channels(paths, series, axes)
            if not self._mode_chosen:
                self.separate.setChecked(several is None)
                self.one_file.setChecked(several is not None)
            source = (several or paths[0]) if self.one_file.isChecked() else self._separate_source(paths)
            if source is not None:
                self.meta = read_metadata(source, series=series, axes=axes)
        except (FociscopeError, ValueError) as exc:
            problem = str(exc)
        self._show_status(paths, problem)
        self._fill_channels()
        keep.pixel_size_um = None
        keep.channel_files = []
        self.set_params(keep)
        self.boundary_group.setExclusive(False)
        for button, on in zip((self.auto_cells, self.draw_cells), answered, strict=True):
            button.setChecked(on)
        self.boundary_group.setExclusive(True)
        self._update_state()

    @staticmethod
    def _file_with_several_channels(paths: list[Path], series: int, axes: str | None) -> Path | None:
        """The first of the first few files that holds more than one channel."""
        from fociscope2d.io import read_image

        for p in paths[:5]:
            try:
                im = read_image(p, series=series, axes=axes)
            except FociscopeError:
                continue
            if im.shape[0] > 1 and "S" not in im.source_axes.upper():
                return p
        return None

    def _separate_source(self, paths: list[Path]) -> Any:
        """One file for every channel label, to read the channel list and pixel size from."""
        from fociscope2d.io import ChannelSet, find_channel_files, group_channel_files
        from fociscope2d.io.channels import label_of

        self._labels, self._single = find_channel_files(paths)
        if self._single is not None or not self._labels:
            return self._single
        sets, _ = group_channel_files(paths, self._labels)
        if sets:
            return sets[0]
        files = tuple((t, next(p for p in paths if label_of(p, self._labels) == t)) for t in self._labels)
        return ChannelSet(paths[0].parent.name, files)

    def _show_status(self, paths: list[Path], problem: str) -> None:
        if problem:
            self.meta_label.setText(f"Cannot read these files: {problem}")
        if self.one_file.isChecked():
            self.files_status.setText("")
        elif self._labels:
            self.files_status.setText(f"Found {len(self._labels)} colour files: {', '.join(self._labels)}. "
                                      "Choose below which is which.")
        elif len(paths) == 1:
            self.files_status.setText(f"{paths[0].name} holds one colour. Add the file for the other colour too.")
        else:
            self.files_status.setText("The file names do not match up. Name them like cell1_C1.tif and "
                                      "cell1_C2.tif, or add the files of one image only.")

    def _channel_text(self, index: int, name: str) -> str:
        """What the channel lists show."""
        if self.one_file.isChecked():
            return f"Channel {index + 1}" if name in ("", f"C{index}") else f"Channel {index + 1}: {name}"
        if self._single is not None:
            return self._single.files[index][1].name
        from fociscope2d.io.channels import label_of

        example = next((p for p in self.paths() if label_of(p, self._labels) == name), None)
        return name if example is None else f"{name}  (like {example.name})"

    def chosen_channels(self) -> list[str]:
        """Separate files: the labels picked for nuclei, foci and phase."""
        names = self._names()
        picked = [self.dapi_combo.currentData()]
        picked += [self.foci_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.foci_list.count())
                   if self.foci_list.item(i).checkState() == Qt.CheckState.Checked]
        picked.append(self.phase_combo.currentData())
        return list(dict.fromkeys(names[i] for i in picked if i is not None and i < len(names)))

    def image_sets(self) -> tuple[list[Any], dict[str, str]]:
        """Separate files: the files of each image for the chosen channels, and what had to be left out."""
        from fociscope2d.io import ChannelSet, group_channel_files
        from fociscope2d.io.channels import label_of

        chosen = self.chosen_channels()
        if len(chosen) < 2:
            return [], {}
        if self._single is not None:
            files = dict(self._single.files)
            return [ChannelSet(self._single.name, tuple((t, files[t]) for t in chosen))], {}
        # files of a colour that was simply not chosen are not a problem
        usable = [p for p in self.paths() if label_of(p, self._labels) in (*chosen, None)]
        return group_channel_files(usable, chosen)

    def _names(self) -> list[str]:
        return list(self.meta["channel_names"]) if self.meta else []

    def _fill_channels(self) -> None:
        names = self._names()
        labels = [self._channel_text(i, n) for i, n in enumerate(names)]
        for combo in (self.dapi_combo, self.phase_combo):
            combo.blockSignals(True)
            combo.clear()
        self.foci_list.blockSignals(True)
        self.foci_list.clear()
        self.phase_combo.addItem("none", None)
        for i, text in enumerate(labels):
            self.dapi_combo.addItem(text, i)
            self.phase_combo.addItem(text, i)
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, i)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.foci_list.addItem(item)
        for combo in (self.dapi_combo, self.phase_combo):
            combo.blockSignals(False)
        self.foci_list.blockSignals(False)
        if self.meta:
            m = self.meta
            size = m["pixel_um_yx"]
            self.meta_label.setText(
                f"Image size {m['x']} x {m['y']} pixels. Pixel size "
                + ("read from the file." if size else "not found in the file: enter it above.")
                + "".join(f"\nnote: {n}" for n in m["notes"]))

    def _spec(self, index: int) -> int | str:
        """Channels are saved by name when every channel has a distinct name, otherwise by index."""
        names = self._names()
        usable = all(names) and len(set(names)) == len(names)
        return names[index] if usable and index < len(names) else index

    def _index(self, spec: int | str | None) -> int | None:
        if spec is None:
            return None
        from fociscope2d.io import resolve_channel

        try:
            return resolve_channel(spec, self._names(), "channel")
        except FociscopeError:
            return None

    # ------------------------------------------------------------------ widgets <-> Params
    def params(self, strict: bool = True) -> Params:
        """Build Params from the widgets. With ``strict``, bad Advanced values raise ParameterError
        (and their fields turn red); otherwise they are skipped."""
        p = Params()
        if self.dapi_combo.currentIndex() >= 0:
            p.dapi = self._spec(self.dapi_combo.currentData())
        p.foci = [self._spec(self.foci_list.item(i).data(Qt.ItemDataRole.UserRole))
                  for i in range(self.foci_list.count())
                  if self.foci_list.item(i).checkState() == Qt.CheckState.Checked]
        phase = self.phase_combo.currentData()
        p.phase = None if phase is None else self._spec(phase)
        if self.separate.isChecked():
            p.channel_files = self.chosen_channels()
        region = self.region()
        if p.phase is not None:
            chosen = REGION_COUNT_IN.get(region or "")
            if chosen and region != "nucleus" and self.outside_box.isChecked():
                chosen = (*chosen, "outside")
            p.count_in = chosen
        size = self._pixel_values()
        meta_size = tuple(self.meta["pixel_um_yx"]) if self.meta and self.meta["pixel_um_yx"] else None
        if size is not None and (meta_size is None or not np.allclose(size, meta_size, rtol=1e-6)):
            p.pixel_size_um = size
        d = p.detection
        d.diameter_min_um, d.diameter_max_um = self.dmin.value(), self.dmax.value()
        d.snr_min = self.snr.value()
        p.cells.method = self.cell_method.currentText()
        if p.phase is not None and self.draw_cells.isChecked():
            p.cells.method = "manual"
        p.nucleus.method = "manual" if self.draw_nuclei.isChecked() and region in ("nucleus", "both") else "auto"
        p.nucleus.drop_border = self.drop_nuc.isChecked()
        p.cells.drop_border = self.drop_cell.isChecked()
        errors = []
        for name, edit in self.adv_edits.items():
            try:
                p.set_value(name, edit.text())
                edit.setStyleSheet("")
                edit.setToolTip("")
            except (ParameterError, ValueError) as exc:
                edit.setStyleSheet(RED)
                edit.setToolTip(str(exc))
                errors.append(f"{name}: {exc}")
        if errors and strict:
            raise ParameterError("; ".join(errors))
        return p

    def set_params(self, p: Params) -> None:
        """Set every widget from ``p`` (channels are matched against the loaded image)."""
        widgets = [self.dapi_combo, self.phase_combo, self.foci_list, *self.region_radios.values(), self.outside_box,
                   *self.pixel_edits, *self.adv_edits.values()]
        for w in widgets:
            w.blockSignals(True)
        try:
            if p.channel_files and not self.separate.isChecked() and self.paths():
                self.separate.setChecked(True)
                self._mode_chosen = True
                self._reload_meta()
            i = self._index(p.dapi)
            self.dapi_combo.setCurrentIndex(-1 if i is None else self.dapi_combo.findData(i))
            j = self._index(p.phase)
            self.phase_combo.setCurrentIndex(0 if j is None else self.phase_combo.findData(j))
            foci = {self._index(c) for c in p.foci}
            for k in range(self.foci_list.count()):
                item = self.foci_list.item(k)
                on = item.data(Qt.ItemDataRole.UserRole) in foci
                item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            chosen = set(p.count_in or ())
            region = ("both" if "cytoplasm" in chosen else "cell" if "cell" in chosen
                      else "nucleus" if "nucleus" in chosen else None)
            self.region_group.setExclusive(False)
            for key, radio in self.region_radios.items():
                radio.setChecked(key == region)
            self.region_group.setExclusive(True)
            self.outside_box.setChecked("outside" in chosen)
            size = p.pixel_size_um or (self.meta["pixel_um_yx"] if self.meta else None)
            for e, v in zip(self.pixel_edits, size or ("", ""), strict=True):
                e.setText(f"{v:.6g}" if v != "" else "")
            for name, edit in self.adv_edits.items():
                edit.setText(value_text(get_dotted(p, name)))
                edit.setStyleSheet("")
        finally:
            for w in widgets:
                w.blockSignals(False)
        d = p.detection
        self.dmin.setValue(d.diameter_min_um)
        self.dmax.setValue(d.diameter_max_um)
        self.snr.setValue(d.snr_min)
        if p.cells.method == "manual":
            self.draw_cells.setChecked(True)
        else:
            self.cell_method.setCurrentText(p.cells.method)
            if p.phase is not None:
                self.auto_cells.setChecked(True)
        (self.draw_nuclei if p.nucleus.method == "manual" else self.auto_nuclei).setChecked(True)
        self.drop_nuc.setChecked(p.nucleus.drop_border)
        self.drop_cell.setChecked(p.cells.drop_border)
        self._update_state()

    def _pixel_values(self) -> tuple[float, float] | None:
        try:
            vals = tuple(float(e.text()) for e in self.pixel_edits)
        except ValueError:
            return None
        return vals if min(vals) > 0 else None  # type: ignore[return-value]

    # ------------------------------------------------------------------ state
    def ready(self) -> tuple[bool, str]:
        """Whether Preview and Run can start, and if not, why."""
        if not self.paths():
            return False, "add at least one image"
        if self.separate.isChecked() and len(self._labels) < 2:
            return False, "add a file for each colour"
        if self.dapi_combo.currentIndex() < 0:
            return False, "choose the DAPI channel"
        if not any(self.foci_list.item(i).checkState() == Qt.CheckState.Checked for i in range(self.foci_list.count())):
            return False, "tick at least one foci channel"
        has_phase = self.phase_combo.currentData() is not None
        region = self.region()
        if has_phase and region is None:
            return False, "choose where to count the foci (box 3)"
        needs_cells = has_phase and region in ("cell", "both")
        if needs_cells and not (self.auto_cells.isChecked() or self.draw_cells.isChecked()):
            return False, "choose how the cell boundaries are found"
        if self._pixel_values() is None:
            return False, "enter the pixel size"
        if self.separate.isChecked() and not self.image_sets()[0]:
            return False, "choose different files for nuclei and foci"
        return True, ""

    def _update_state(self, *_: Any) -> None:
        has_phase = self.phase_combo.currentData() is not None
        region = self.region()
        want_cell = has_phase and region in ("cell", "both")
        want_nuc = region in ("nucleus", "both")
        self.count_widget.setVisible(has_phase)
        self.outside_box.setVisible(has_phase and region != "nucleus")
        self.nucleus_only_label.setVisible(not has_phase)
        self.count_hint.setVisible(has_phase and region is None)
        self.boundary_widget.setVisible(want_cell)
        self.nucleus_widget.setVisible(want_nuc)
        drawing_cells = want_cell and self.draw_cells.isChecked()
        drawing_nuclei = want_nuc and self.draw_nuclei.isChecked()
        self.draw_btn.setVisible(drawing_cells)
        self.drawn_label.setVisible(drawing_cells)
        self.draw_nuc_btn.setVisible(drawing_nuclei)
        self.drawn_nuc_label.setVisible(drawing_nuclei)
        if drawing_cells:
            self._show_drawn("cells", self.drawn_label)
        if drawing_nuclei:
            self._show_drawn("nuclei", self.drawn_nuc_label)
        bad_size = self._pixel_values() is None
        for e in self.pixel_edits:
            e.setStyleSheet(RED if bad_size else "")
        ok, why = self.ready()
        busy = self._worker is not None and self._worker.isRunning()
        self.preview_btn.setEnabled(ok and not busy)
        self.run_btn.setEnabled(ok and not busy and bool(self.out_edit.text().strip()))
        tip = "" if ok else f"Cannot start yet: {why}."
        self.preview_btn.setToolTip(tip)
        self.run_btn.setToolTip(tip or ("" if self.out_edit.text().strip() else "Choose an output folder."))

    def _checked_params(self) -> Params | None:
        try:
            p = self.params()
            if self.region() == "nucleus":
                p.phase = None  # the phase picture is not needed to count in nuclei
            p.validate()
            return p
        except FociscopeError as exc:
            QMessageBox.warning(self, "fociscope2d", str(exc))
            return None

    def _start(self, fn: Callable[[_Worker], Any], on_done: Callable[[Any], None]) -> None:
        self._cancel = False
        self._worker = w = _Worker(fn)
        w.done.connect(on_done)
        w.failed.connect(lambda msg: QMessageBox.warning(self, "fociscope2d", msg))
        w.progress.connect(self._on_progress)
        w.finished.connect(self._on_finished)
        self.cancel_btn.setEnabled(True)
        self._update_state()
        w.start()

    def _on_finished(self) -> None:
        if self.progress.maximum() == 0:  # preview busy indicator
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
        self.cancel_btn.setEnabled(False)
        self._update_state()

    def _request_cancel(self) -> None:
        self._cancel = True
        self.cancel_btn.setEnabled(False)
        self.log_view.appendPlainText("Cancel requested: stopping after the current image.")

    def _on_progress(self, done: int, total: int, name: str) -> None:
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(done)
        if name:
            self.progress.setFormat(f"%v / %m images  ({name})")
        else:
            self.progress.setFormat("%v / %m images")

    # ------------------------------------------------------------------ cell boundaries
    def _source_for(self, path: Path) -> Any:
        """What is analysed for a listed file: the file, or the channel files of its image."""
        if not self.separate.isChecked():
            return path
        sets, _ = self.image_sets()
        if not sets:
            return None
        return next((s for s in sets if path in [f for _, f in s.files]), sets[0])

    @staticmethod
    def _outline_file(source: Any, kind: str = "cells") -> Path:
        from fociscope2d.outlines import outline_path

        if isinstance(source, Path):
            return outline_path(source.resolve().parent, source.stem, kind)
        return outline_path(source.folder, source.name, kind)

    def _show_drawn(self, kind: str, label: QLabel) -> None:
        source = self._source_for(self._selected_path()) if self.paths() else None
        what = "Cell" if kind == "cells" else "Nucleus"
        if source is None:
            label.setText("Choose the channels first.")
        elif self._outline_file(source, kind).is_file():
            label.setText(f"{what} boundaries saved for {source.name}. Press the button to change them.")
        else:
            label.setText(f"Nothing drawn yet for {source.name}.")

    @staticmethod
    def _drawn_kinds(p: Params) -> list[str]:
        """The outlines the user draws for these settings, cells first."""
        kinds = []
        if p.phase is not None and p.cells.method == "manual":
            kinds.append("cells")
        if p.nucleus.method == "manual":
            kinds.append("nuclei")
        return kinds

    def draw_selected(self, kind: str | None = None) -> None:
        """Draw for all images, starting with the selected one (``kind`` None: every outline that is drawn)."""
        if not self.paths():
            return
        p = self._checked_params()
        if p is None:
            return
        sources = self._sources()
        selected = self._source_for(self._selected_path())
        if not sources or selected is None:
            return
        first = next((i for i, s in enumerate(sources) if self._key(s) == self._key(selected)), 0)
        order = sources[first:] + sources[:first]
        kinds = [kind] if kind else self._drawn_kinds(p)
        self._draw_session(order, kinds, only_missing=False)
        self._update_state()

    def _sources(self) -> list[Any]:
        if not self.separate.isChecked():
            return list(self.paths())
        return list(self.image_sets()[0])

    @staticmethod
    def _key(source: Any) -> str:
        return str(source) if isinstance(source, Path) else str(source.name)

    @staticmethod
    def _name(source: Any) -> str:
        return source.name if isinstance(source, Path) else str(source.name)

    def _draw_session(self, sources: list[Any], kinds: list[str], only_missing: bool) -> tuple[list[Any], bool]:
        """Walk through the images one by one, drawing each outline that is needed.

        Returns the images that can be analysed and whether the user stopped. With ``only_missing`` the
        outlines that already exist are not shown."""
        todo = [(s, [k for k in kinds if not (only_missing and self._outline_file(s, k).is_file())])
                for s in sources]
        todo = [(s, ks) for s, ks in todo if ks]
        skipped: set[str] = set()
        for i, (source, ks) in enumerate(todo, 1):
            for j, kind in enumerate(ks, 1):
                what = "cell" if kind == "cells" else "nucleus"
                heading = f"Image {i} of {len(todo)}: {self._name(source)}"
                if len(ks) > 1:
                    heading += f"    (outline {j} of {len(ks)}: {what})"
                status = self.draw_outline(source, kind, heading, skippable=len(todo) > 1)
                if status == "stopped":
                    self.log_view.appendPlainText("Drawing stopped.")
                    return [], True
                if status != "saved":
                    skipped.add(self._key(source))
                    self.log_view.appendPlainText(f"SKIPPED  {self._name(source)}: not drawn")
                    break
        if todo:
            self.log_view.appendPlainText(f"Drawing finished: {len(todo) - len(skipped)} of {len(todo)} image(s) done.")
        return [s for s in sources if self._key(s) not in skipped], False

    def draw_boundaries(self, source: Any, kind: str = "cells") -> bool:
        """Show the drawing window for one image and save the result. False if nothing was saved."""
        return self.draw_outline(source, kind) == "saved"

    def draw_outline(self, source: Any, kind: str = "cells", heading: str = "", skippable: bool = False) -> str:
        """Show the drawing window for one image. "saved", "skipped", "stopped" or "failed"."""
        from fociscope2d.draw import DrawDialog
        from fociscope2d.io import read_image, resolve_channel
        from fociscope2d.outlines import load_outlines, save_outlines

        p = self._checked_params()
        if p is None:
            return "failed"
        try:
            image = read_image(source, series=p.series, axes=p.axes)
            names = list(image.channel_names)
            # cell outlines are drawn on the phase channel (nuclei in blue behind), nucleus outlines on DAPI
            dapi = image.channel(resolve_channel(p.dapi, names, "DAPI"))
            if kind == "cells":
                shown, behind = image.channel(resolve_channel(p.phase, names, "phase")), dapi
            else:
                shown, behind = dapi, None
        except FociscopeError as exc:
            QMessageBox.warning(self, "fociscope2d", str(exc))
            return "failed"
        file = self._outline_file(source, kind)
        old: list = []
        if file.is_file():
            try:
                old = load_outlines(file, shown.shape, kind)
            except FociscopeError as exc:
                self.log_view.appendPlainText(f"WARNING  {exc}")
        dialog = DrawDialog(self, self._name(source), shown, behind, old, kind, heading, skippable,
                            "phase" if kind == "cells" else "DAPI")
        if not dialog.exec():
            return "skipped" if dialog.skipped else "stopped"
        try:
            save_outlines(file, dialog.outlines, shown.shape, kind)
        except OSError as exc:
            QMessageBox.warning(self, "fociscope2d", f"Cannot save the boundaries in {file.parent}: {exc}")
            return "failed"
        what = "cell" if kind == "cells" else "nucleus"
        self.log_view.appendPlainText(f"{len(dialog.outlines)} {what} boundaries saved to {file}")
        return "saved"

    # ------------------------------------------------------------------ preview
    def _selected_path(self) -> Path:
        items = self.file_list.selectedItems()
        return Path(items[0].text()) if items else self.paths()[0]

    def start_preview(self) -> None:
        p = self._checked_params()
        if p is None:
            return
        path: Any = self._selected_path()
        if self.separate.isChecked():
            sets, _ = self.image_sets()
            path = next((s for s in sets if path in [f for _, f in s.files]), sets[0])
        kinds = self._drawn_kinds(p)
        if kinds:
            _, stopped = self._draw_session([path], kinds, only_missing=True)
            if stopped or any(not self._outline_file(path, k).is_file() for k in kinds):
                return
            self._update_state()
        self.log_view.appendPlainText(f"Preview: {path.name}")
        self.progress.setMaximum(0)  # busy indicator

        def job(_: _Worker) -> Any:
            from fociscope2d.pipeline import analyze_image

            return analyze_image(path, p)

        self._start(job, self.show_result)

    def show_result(self, res: Any) -> None:
        """Show an :class:`~fociscope2d.ImageResult`: overlay and counts."""
        self.progress.setMaximum(1)
        self.progress.setValue(1)
        self._preview = res
        self._batch_pictures, self._input_pictures = {}, {}
        self._overlay_cache.clear()
        self.preview_channel.blockSignals(True)
        self.preview_channel.clear()
        self.preview_channel.addItems(list(res.channels))
        self.preview_channel.blockSignals(False)
        self._fill_counts(res.summary)
        for w in res.warnings:
            self.log_view.appendPlainText(f"WARNING  {w}")
        self._show_overlay()

    def _show_overlay(self, *_: Any) -> None:
        res = self._preview
        ch = self.preview_channel.currentText()
        if res is None and ch in self._batch_pictures:
            self.view.set_file(self._batch_pictures[ch])
            return
        if res is None and ch in self._input_pictures:
            self.view.set_array(self._input_pictures[ch])
            return
        if res is None or not ch:
            return
        if ch not in self._overlay_cache:
            from fociscope2d.figures import figure_rgba, overlay

            img = res.data.channel(res.channels[ch])
            fig = overlay(res, ch, img, res.foci[res.foci.channel == ch], None)
            self._overlay_cache[ch] = figure_rgba(fig)
        self.view.set_array(self._overlay_cache[ch])

    def _fill_counts(self, summary: Any) -> None:
        cols = [c for c in summary.columns if c not in ("image", "channel")]
        self.counts.clear()
        self.counts.setRowCount(len(cols))
        self.counts.setColumnCount(len(summary))
        self.counts.setHorizontalHeaderLabels([str(c) for c in summary["channel"]])
        self.counts.setVerticalHeaderLabels(cols)
        for j, (_, row) in enumerate(summary.iterrows()):
            for i, c in enumerate(cols):
                v = row[c]
                text = f"{v:.3g}" if isinstance(v, float) else str(v)
                self.counts.setItem(i, j, QTableWidgetItem(text))
        self.counts.resizeColumnsToContents()

    # ------------------------------------------------------------------ batch
    def start_batch(self) -> None:
        p = self._checked_params()
        if p is None:
            return
        paths: list[Any] = self.paths()
        out = Path(self.out_edit.text().strip())
        if self.separate.isChecked():
            paths, skipped = self.image_sets()
            for key, why in skipped.items():
                self.log_view.appendPlainText(f"SKIPPED  {Path(key).name}: {why}")
        kinds = self._drawn_kinds(p)
        if kinds:
            # ask for every image that lacks an outline; an image left undrawn is left out
            paths, stopped = self._draw_session(paths, kinds, only_missing=True)
            if stopped or not paths:
                return
            self._update_state()
        self.progress.setMaximum(len(paths))
        self.progress.setValue(0)

        def job(w: _Worker) -> Any:
            from fociscope2d.pipeline import analyze_batch

            return analyze_batch(paths, p, out, progress=w.progress.emit, should_stop=lambda: self._cancel)

        self._start(job, self._batch_done)

    def _show_batch_picture(self, res: Any) -> None:
        """After a batch, show the check picture and counts of the first image that was analysed."""
        if res.summary.empty:
            return
        first = str(res.summary.image.iloc[0])
        found = sorted(Path(res.run_dir).rglob("overlay_*.png"))
        folder = next((f.parent for f in found if f.parent.name == first), None)
        if folder is None:
            return
        self._preview, self._input_pictures = None, {}
        self._overlay_cache.clear()
        self._batch_pictures = {f.stem[len("overlay_"):]: f for f in sorted(folder.glob("overlay_*.png"))}
        self.preview_channel.blockSignals(True)
        self.preview_channel.clear()
        self.preview_channel.addItems(list(self._batch_pictures))
        self.preview_channel.blockSignals(False)
        self._fill_counts(res.summary[res.summary.image == first])
        self._show_overlay()
        self.log_view.appendPlainText(f"Showing {first} in the preview; the other images are in the results folder.")

    def _batch_done(self, res: Any) -> None:
        n = 0 if res.summary.empty else res.summary.image.nunique()
        self.log_view.appendPlainText(f"{n} image(s) analysed, results in {res.run_dir}")
        self._show_batch_picture(res)
        for path, msg in res.failed.items():
            self.log_view.appendPlainText(f"FAILED  {Path(path).name}: {msg}")


def launch(argv: list[str] | None = None) -> int:
    """Open the window and run the Qt event loop; returns the exit code."""
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv[:1])
    win = MainWindow()
    win.show()
    return int(app.exec())
