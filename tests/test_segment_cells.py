import numpy as np
import pytest

from fociscope2d.errors import ParameterError
from fociscope2d.params import CellParams
from fociscope2d.segment import segment_cells
from fociscope2d.segment.cells import _match, _warnings
from fociscope2d.synthetic import NO_NUCLEUS_CELL_ID, TOUCHING_NUCLEI

from conftest import synth


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def run(s, **kw):
    return segment_cells(s.phase, s.nuclei, s.pixel_um[1], CellParams(**kw))


@pytest.mark.parametrize("seed", [0, 1])
def test_classical_cells_match_truth(seed):
    s = synth(seed)
    r = run(s)
    assert len(r.table) == 5 and not r.table.multinucleated.any()
    assert not r.nucleus_cell.no_cell.any()
    for n, c in zip(r.nucleus_cell.nucleus_id, r.nucleus_cell.cell_id, strict=True):
        assert iou(r.labels == c, s.cells == n) > 0.7, (n, iou(r.labels == c, s.cells == n))
    assert any("multinucleated" in n for n in r.notes)
    assert any("classical" in w for w in r.warnings)


def test_touching_cells_are_two_cells():
    s = synth(0)
    r = run(s)
    a, b = TOUCHING_NUCLEI
    owner = dict(zip(r.nucleus_cell.nucleus_id, r.nucleus_cell.cell_id, strict=True))
    assert owner[a] != owner[b] and owner[a] and owner[b]


def test_hard_phase_still_finds_each_cell():
    s = synth(0, hard_phase=True)
    r = run(s)
    assert len(r.table) == 5
    owner = dict(zip(r.nucleus_cell.nucleus_id, r.nucleus_cell.cell_id, strict=True))
    for n in range(1, 6):
        assert iou(r.labels == owner[n], s.cells == n) > 0.6


def test_cell_without_nucleus_is_ignored():
    s = synth(0, no_nucleus_cell=True)  # a 38 um2 cell: below the default 50 um2 minimum
    assert run(s).n_small >= 1
    r = run(s, min_area_um2=20)
    assert r.n_no_nucleus >= 1 and len(r.table) == 5
    assert (r.labels[s.cells == NO_NUCLEUS_CELL_ID] == 0).mean() > 0.9


def _toy():
    """Three cells: one with two nuclei, one with one, one with none; plus a nucleus outside every cell."""
    lab = np.zeros((100, 160), np.int32)
    lab[10:60, 5:75] = 1
    lab[10:60, 80:120] = 2
    lab[70:90, 20:40] = 3
    lab[40:100, 130:160] = 4  # touches the edge
    nuc = np.zeros_like(lab)
    nuc[25:40, 15:30] = 1
    nuc[25:40, 50:65] = 2
    nuc[25:40, 95:110] = 3
    nuc[70:85, 60:75] = 4  # no cell
    nuc[60:75, 140:155] = 5
    return lab, nuc


def test_matching_flags_and_split():
    lab, nuc = _toy()
    labels, t, nc, n_no = _match(lab, nuc, 0.2, CellParams())
    assert n_no == 1 and len(t) == 3
    multi = t[t.multinucleated].iloc[0]
    assert multi.n_nuclei == 2 and multi.nucleus_ids == "1;2"
    assert nc.set_index("nucleus_id").no_cell.to_dict() == {1: False, 2: False, 3: False, 4: True, 5: False}
    assert t.set_index("nucleus_ids").touches_edge["5"]

    labels, t, nc, _ = _match(lab, nuc, 0.2, CellParams(multinucleated="split"))
    assert len(t) == 4 and not t.multinucleated.any()
    owner = nc.set_index("nucleus_id").cell_id
    assert owner[1] != owner[2] and owner[1] and owner[2]
    assert (labels > 0).sum() == ((lab > 0) & (lab != 3)).sum()  # the split keeps every pixel of the cell


def test_unreliable_outline_warnings():
    lab, nuc = _toy()
    hug = np.where(nuc > 0, nuc, 0)  # cells equal to their nuclei
    labels, t, nc, n_no = _match(hug, nuc, 0.2, CellParams())
    w = _warnings(t, nc, nuc, labels, 0.2, CellParams(), n_no)
    assert any("follow the nuclei" in x for x in w)
    assert any("barely larger than their nucleus" in x and "1, 2" in x for x in w)
    labels, t, nc, n_no = _match(lab, nuc, 0.2, CellParams())
    w = _warnings(t, nc, nuc, labels, 0.2, CellParams(), n_no)
    assert any("no cell around them" in x for x in w)
    big = lab.copy()
    big[:, :] = np.where(lab == 0, 0, lab)
    big[5:95, 5:75] = 1  # one cell much larger than the others
    labels, t, nc, n_no = _match(big, nuc, 0.2, CellParams(area_warn_ratio=1.5))
    assert t.area_outlier.any()
    assert any("median cell" in x for x in _warnings(t, nc, nuc, labels, 0.2, CellParams(), n_no))


def test_bad_options():
    s = synth(0)
    with pytest.raises(ParameterError, match="classical or cellpose"):
        run(s, method="magic")
