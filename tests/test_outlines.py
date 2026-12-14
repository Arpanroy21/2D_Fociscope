"""Hand-drawn cell boundaries."""

import numpy as np
import pytest

from fociscope2d import Params, analyze_image
from fociscope2d.errors import ParameterError
from fociscope2d.outlines import labels_from_outlines, load_outlines, outline_path, save_outlines
from fociscope2d.params import CellParams

from conftest import synth


def square(x, y, r):
    return [(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r)]


def test_save_load_and_fill(tmp_path):
    f = outline_path(tmp_path, "a.ome")
    assert f.name == "a_cells.json"
    save_outlines(f, [square(20, 20, 10), square(28, 20, 10)], (50, 60))
    labels = labels_from_outlines(load_outlines(f, (50, 60)), (50, 60))
    assert labels[20, 12] == 1 and labels[20, 36] == 2 and labels[20, 24] == 1  # the first keeps the overlap
    with pytest.raises(ParameterError, match="Draw the boundaries again"):
        load_outlines(f, (60, 60))


def test_only_drawn_cells_are_counted_and_split_by_compartment(tmp_path):
    s = synth(0)
    path = s.save_tiff(tmp_path / "img.ome.tif")
    p = Params(dapi="DAPI", foci=["FOCI"], phase="PHASE", count_in=("nucleus", "cytoplasm", "cell"),
               cells=CellParams(method="manual"))
    with pytest.raises(ParameterError, match="No cell boundaries drawn"):
        analyze_image(path, p)
    nuclei = analyze_image(path, Params(dapi="DAPI", foci=["FOCI"])).nuclei
    row = nuclei.table.iloc[int(np.argmax(nuclei.table.area_um2))]
    nid = int(row.nucleus_id)
    yy, xx = np.nonzero(nuclei.labels == nid)
    h, w = nuclei.labels.shape
    cx, cy = xx.mean(), yy.mean()
    r = max(np.ptp(xx), np.ptp(yy)) * 0.9
    drawn = [(min(max(x, 0), w - 1), min(max(y, 0), h - 1)) for x, y in square(cx, cy, r)]
    save_outlines(outline_path(tmp_path, "img"), [drawn], nuclei.labels.shape)
    res = analyze_image(path, p)
    cells = res.cells
    assert len(cells) == 1 and not cells.no_cell.any()
    total = cells.foci_foci_cell[0]
    assert total == cells.foci_foci_nucleus[0] + cells.foci_foci_cytoplasm[0] > 0
    assert res.summary.n_nuclei[0] >= 1 and res.summary.n_cells[0] == 1
    assert set(res.foci.excluded_reason) <= {"", "no_cell", "outside", "gated"}
