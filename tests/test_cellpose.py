"""Cellpose backend. The real-model tests need ``fociscope2d[cellpose]`` and are marked ``cellpose``
(run them with ``pytest -m cellpose``); they are skipped in CI."""

import sys

import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from fociscope2d.errors import MissingExtraError
from fociscope2d.params import CellParams
from fociscope2d.segment import cellpose_backend, segment_cells
from fociscope2d.synthetic import TOUCHING_NUCLEI

from conftest import synth


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def test_missing_extra_names_the_install_command(monkeypatch):
    monkeypatch.setitem(sys.modules, "cellpose", None)
    monkeypatch.setattr(cellpose_backend, "_MODEL", None)
    s = synth(0)
    with pytest.raises(MissingExtraError, match=r"fociscope2d\[cellpose\]"):
        segment_cells(s.phase, s.nuclei, s.pixel_um[1], CellParams(method="cellpose"))


def _run(s, phase=None, **kw):
    pytest.importorskip("cellpose")
    return segment_cells(s.phase if phase is None else phase, s.nuclei, s.pixel_um[1],
                         CellParams(method="cellpose", **kw), dapi=s.dapi)


def _owner(r):
    return dict(zip(r.nucleus_cell.nucleus_id, r.nucleus_cell.cell_id, strict=True))


@pytest.mark.cellpose
def test_cellpose_cells_match_truth():
    s = synth(0)
    r = _run(s)
    owner = _owner(r)
    assert all(owner.values())
    for n in (1, 2, 3):
        assert iou(r.labels == owner[n], s.cells == n) > 0.9
    assert not any("classical" in w for w in r.warnings)
    # the synthetic touching pair has a faint border (about the cell texture): Cellpose may merge it,
    # and then the merged cell must be flagged, never silently counted as one ordinary cell
    a, b = TOUCHING_NUCLEI
    if owner[a] == owner[b]:
        assert r.table.set_index("cell_id").multinucleated[owner[a]]


@pytest.mark.cellpose
def test_cellpose_separates_touching_cells_with_a_visible_border():
    s = synth(0)
    plane = s.phase
    a, b = TOUCHING_NUCLEI
    border = find_boundaries(s.cells, mode="inner") & ndi.binary_erosion(s.cells > 0, iterations=3)
    border &= np.isin(s.cells, [a, b])
    line = ndi.gaussian_filter(border.astype(float), 1.0)
    plane = plane + 2 * plane[s.cells == a].std() * line / line.max()  # border = 2 x cell texture
    r = _run(s, phase=plane)
    owner = _owner(r)
    assert owner[a] != owner[b] and not r.table.multinucleated.any()


@pytest.mark.cellpose
def test_cellpose_flags_and_splits_multinucleated_cell():
    s = synth(0, multinucleated_cell=True)
    a, b = TOUCHING_NUCLEI
    r = _run(s)
    multi = r.table[r.table.multinucleated]
    assert len(multi) == 1 and multi.iloc[0].nucleus_ids == f"{a};{b}"
    r = _run(s, multinucleated="split")
    owner = dict(zip(r.nucleus_cell.nucleus_id, r.nucleus_cell.cell_id, strict=True))
    assert not r.table.multinucleated.any() and owner[a] != owner[b]
