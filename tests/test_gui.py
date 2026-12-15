"""GUI: only the conversion between widgets and Params is tested (the rest is the tested public API)."""

import os
import subprocess
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

# A Qt that cannot load its platform plugin aborts the whole process, so try it in a child first.
# (This happens e.g. in a venv inside an iCloud-synced folder, where macOS marks the plugin files hidden.)
_probe = subprocess.run([sys.executable, "-c", "from PySide6.QtWidgets import QApplication; QApplication([])"],
                        capture_output=True, text=True, timeout=60)
if _probe.returncode != 0:
    pytest.skip("Qt cannot start here: " + (_probe.stderr.strip().splitlines() or ["unknown error"])[0],
                allow_module_level=True)

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from fociscope2d.gui import NUCLEUS_ONLY, MainWindow, advanced_fields  # noqa: E402
from fociscope2d.params import Params  # noqa: E402

from conftest import synth  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def image(tmp_path_factory):
    return synth(0).save_tiff(tmp_path_factory.mktemp("img") / "cells.ome.tif")


@pytest.fixture
def win(app, image):
    w = MainWindow()
    w.add_paths([image])
    yield w
    w.close()


def tick_foci(w, *names):
    for i in range(w.foci_list.count()):
        item = w.foci_list.item(i)
        on = any(item.text().split(": ")[-1].split("  (")[0] in (n, f"{n}.ome.tif") for n in names)
        item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)


def test_window_builds_and_reads_channels(win):
    assert win.dapi_combo.count() == 3 and win.phase_combo.count() == 4  # 3 channels + "none"
    assert all(e.text() for e in win.pixel_edits)
    assert win.out_edit.text()
    assert set(win.adv_edits) == set(advanced_fields())


def test_widgets_params_round_trip(win):
    p = Params(dapi="DAPI", foci=["FOCI"], phase="PHASE", count_in=("nucleus", "cytoplasm", "outside"),
               pixel_size_um=(0.2, 0.2))
    p.detection.snr_min = 3.25
    p.detection.diameter_max_um = 0.9
    p.detection.snr_min_nucleus = 4.0
    p.nucleus.threshold = "otsu"
    p.nucleus.drop_border = False
    p.cells.cellpose_diameter_um = 25.0
    p.output.label_images = False
    p.performance.tile_px = 512
    win.set_params(p)
    assert win.params().to_dict() == p.to_dict()


def test_defaults_round_trip_keep_metadata_pixel_size(win):
    p = Params(dapi="DAPI", foci=["FOCI"])
    win.set_params(p)
    out = win.params()
    assert out.pixel_size_um is None  # matches the file, so no override is stored
    assert out.to_dict() == p.to_dict()


def test_count_in_shown_only_with_phase_and_required(win):
    win.set_params(Params(dapi="DAPI", foci=["FOCI"]))
    assert win.nucleus_only_label.text() == NUCLEUS_ONLY
    assert not win.count_widget.isVisibleTo(win) and win.nucleus_only_label.isVisibleTo(win)
    assert win.preview_btn.isEnabled() and win.run_btn.isEnabled()

    win.phase_combo.setCurrentIndex(win.phase_combo.findText("Channel 3: PHASE"))
    assert win.count_widget.isVisibleTo(win) and not win.nucleus_only_label.isVisibleTo(win)
    assert not win.preview_btn.isEnabled() and not win.run_btn.isEnabled()
    assert not any(r.isChecked() for r in win.region_radios.values())  # nothing chosen for the user
    assert not win.preview_btn.isEnabled() and "where to count" in win.ready()[1]
    win.region_radios["cell"].setChecked(True)
    assert not win.preview_btn.isEnabled()  # how to find the boundaries is still open
    win.auto_cells.setChecked(True)
    assert win.preview_btn.isEnabled() and win.run_btn.isEnabled()
    assert win.params().count_in == ("cell",)


def test_missing_inputs_block_run(win):
    win.set_params(Params(dapi="DAPI", foci=["FOCI"]))
    tick_foci(win)
    assert not win.run_btn.isEnabled() and "foci" in win.ready()[1]
    tick_foci(win, "FOCI")
    win.pixel_edits[0].setText("")
    assert not win.run_btn.isEnabled() and "pixel size" in win.ready()[1]
    assert win.pixel_edits[0].styleSheet()


def test_bad_advanced_value_is_marked(win):
    win.set_params(Params(dapi="DAPI", foci=["FOCI"]))
    win.adv_edits["detection.min_distance_um"].setText("abc")
    with pytest.raises(Exception, match="min_distance_um"):
        win.params()
    assert win.adv_edits["detection.min_distance_um"].styleSheet()


def plane(path):
    import numpy as np
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.zeros((32, 32), np.uint16), imagej=True, resolution=(5, 5),
                     metadata={"axes": "YX", "unit": "um"})
    return path


def choose(w, dapi, foci):
    w.dapi_combo.setCurrentIndex(w.dapi_combo.findText(dapi))
    for i in range(w.foci_list.count()):
        item = w.foci_list.item(i)
        item.setCheckState(Qt.CheckState.Checked if item.text() == foci else Qt.CheckState.Unchecked)


def test_two_single_colour_files_added_one_at_a_time(app, tmp_path):
    w = MainWindow()
    w.add_paths([plane(tmp_path / "C1.tif")])
    assert w.separate.isChecked() and "Add the file for the other colour" in w.files_status.text()
    assert not w.preview_btn.isEnabled()
    w.add_paths([plane(tmp_path / "C2.tif")])
    texts = [w.dapi_combo.itemText(i) for i in range(w.dapi_combo.count())]
    assert texts == ["C1  (like C1.tif)", "C2  (like C2.tif)"]
    assert w.dapi_combo.currentIndex() == -1  # the window does not guess which colour is which
    choose(w, texts[0], texts[1])
    assert w.preview_btn.isEnabled()
    assert w.params().channel_files == ["C1", "C2"] and len(w.image_sets()[0]) == 1
    w.close()


def test_files_from_different_folders_with_unrelated_names(app, tmp_path):
    w = MainWindow()
    w.add_paths([plane(tmp_path / "a" / "blue nuclei.tif")])
    w.add_paths([plane(tmp_path / "b" / "red.tif")])
    texts = [w.dapi_combo.itemText(i) for i in range(w.dapi_combo.count())]
    assert texts == ["blue nuclei.tif", "red.tif"]
    choose(w, texts[0], texts[1])
    assert w.preview_btn.isEnabled() and len(w.image_sets()[0]) == 1
    w.close()


def test_several_images_and_an_unused_third_colour(app, tmp_path):
    w = MainWindow()
    w.add_paths([plane(tmp_path / f"cell{i}_{c}.tif") for i in (1, 2) for c in ("C1", "C2", "C3")])
    w.add_paths([plane(tmp_path / "cell3_C1.tif")])
    texts = [w.dapi_combo.itemText(i) for i in range(w.dapi_combo.count())]
    choose(w, texts[0], texts[1])
    sets, skipped = w.image_sets()
    assert [s.name for s in sets] == ["cell1", "cell2"]
    assert [v for v in skipped.values()] == ["no file ending in C2"]
    w.close()


def test_one_file_with_all_colours_stays_in_one_file_mode(win):
    assert win.one_file.isChecked() and win.files_status.text() == ""
    assert win.dapi_combo.itemText(0) == "Channel 1: DAPI"


def mouse(canvas, kind, x, y):
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent

    pos = canvas.to_screen(x, y)
    types = {"press": QEvent.Type.MouseButtonPress, "move": QEvent.Type.MouseMove,
             "release": QEvent.Type.MouseButtonRelease}
    left = Qt.MouseButton.LeftButton
    QApplication.sendEvent(canvas, QMouseEvent(types[kind], pos, QPointF(pos), left, left,
                                               Qt.KeyboardModifier.NoModifier))


def click(canvas, x, y):
    mouse(canvas, "press", x, y)
    mouse(canvas, "release", x, y)


def test_drawing_by_tracing_and_by_clicking(app):
    import numpy as np

    from fociscope2d.draw import DrawDialog

    d = DrawDialog(None, "x", np.zeros((400, 500), np.uint16), None, [])
    d.show()
    app.processEvents()
    c = d.canvas
    assert not d.buttons["Save boundaries"].isEnabled()
    mouse(c, "press", 50, 50)  # trace a square and let go
    for x, y in ((200, 50), (200, 200), (50, 200), (52, 60)):
        mouse(c, "move", x, y)
    mouse(c, "release", 52, 60)
    assert len(d.outlines) == 1 and not c.current
    for x, y in ((300, 100), (420, 100), (420, 250)):  # click point by point, then the first point again
        click(c, x, y)
    assert len(d.outlines) == 1
    click(c, 300, 100)
    assert len(d.outlines) == 2 and not c.current
    assert abs(d.outlines[1][1][0] - 420) < 3
    c.undo()
    assert len(d.outlines) == 1 and d.count_label.text() == "1 cell drawn"
    d.close()


def test_choosing_how_boundaries_are_found(win, app, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QDialog

    from fociscope2d.draw import DrawDialog

    win.dapi_combo.setCurrentIndex(0)
    tick_foci(win, "FOCI")
    win.phase_combo.setCurrentIndex(win.phase_combo.findText("Channel 3: PHASE"))
    win.region_radios["both"].setChecked(True)
    assert not win.auto_cells.isChecked() and not win.draw_cells.isChecked()
    assert not win.preview_btn.isEnabled() and "boundaries" in win.preview_btn.toolTip()
    win.auto_cells.setChecked(True)
    assert win.preview_btn.isEnabled() and win.params().cells.method == "classical"
    win.draw_cells.setChecked(True)
    assert win.params().cells.method == "manual" and win.one_file.isChecked()
    assert "Nothing drawn yet" in win.drawn_label.text()

    def draw(dialog):
        dialog.canvas.outlines = [[(10, 10), (100, 10), (100, 100)]]
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(DrawDialog, "exec", draw)
    win.draw_selected("cells")
    assert "boundaries saved" in win.drawn_label.text()
    file = win._outline_file(win.paths()[0])
    assert file.is_file()
    file.unlink()


def test_nucleus_outlines_can_be_drawn_for_each_choice(win, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from fociscope2d.draw import DrawDialog

    win.dapi_combo.setCurrentIndex(0)
    tick_foci(win, "FOCI")
    win.phase_combo.setCurrentIndex(win.phase_combo.findText("Channel 3: PHASE"))
    win.region_radios["both"].setChecked(True)
    win.auto_cells.setChecked(True)
    assert win.nucleus_widget.isVisibleTo(win) and win.boundary_widget.isVisibleTo(win)
    assert win.params().nucleus.method == "auto" and not win.draw_nuc_btn.isVisibleTo(win)
    win.draw_nuclei.setChecked(True)
    p = win.params()
    assert p.nucleus.method == "manual" and p.count_in == ("nucleus", "cytoplasm")
    assert win.draw_nuc_btn.isVisibleTo(win) and "Nothing drawn yet" in win.drawn_nuc_label.text()
    win.region_radios["cell"].setChecked(True)  # the whole cell: nuclei are found from DAPI
    assert win.params().nucleus.method == "auto" and not win.nucleus_widget.isVisibleTo(win)
    win.region_radios["nucleus"].setChecked(True)  # nucleus only: no cell outlines needed
    assert win.nucleus_widget.isVisibleTo(win) and not win.boundary_widget.isVisibleTo(win)
    assert win.params().count_in == ("nucleus",) and win._checked_params().phase is None

    win.region_radios["both"].setChecked(True)
    win.draw_cells.setChecked(True)
    seen = []

    def draw(dialog):
        seen.append(dialog.kind)
        dialog.canvas.outlines = [[(10, 10), (100, 10), (100, 100)]]
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(DrawDialog, "exec", draw)
    win.draw_selected()
    assert seen == ["cells", "nuclei"]
    for kind in ("cells", "nuclei"):
        win._outline_file(win.paths()[0], kind).unlink()


def test_batch_shows_the_first_image_in_the_preview(win, tmp_path):
    from fociscope2d.pipeline import analyze_batch

    win.dapi_combo.setCurrentIndex(0)
    tick_foci(win, "FOCI")
    res = analyze_batch(win.paths(), win.params(), tmp_path)
    win._batch_done(res)
    assert not win.view.pixmap().isNull() and win.preview_channel.count() >= 1
    assert win.counts.columnCount() == win.preview_channel.count() and win._preview is None
    assert "Showing" in win.log_view.toPlainText()


def test_added_file_is_shown_before_anything_is_run(win):
    assert not win.view.pixmap().isNull()  # the fixture added one file
    labels = [win.preview_channel.itemText(i) for i in range(win.preview_channel.count())]
    assert labels[0] == "All channels" and len(labels) == 4  # all together, then the three channels
    win.preview_channel.setCurrentIndex(2)
    assert not win.view.pixmap().isNull() and win._preview is None
    win.file_list.selectAll()
    win._remove_selected()
    assert win.view.text() == "Preview shows here"
