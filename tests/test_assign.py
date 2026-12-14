"""Compartment assignment and count tables: brief items (c) excluded compartments and (e) consistency."""

import numpy as np
import pandas as pd
import pytest

from fociscope2d import Params, analyze_image
from fociscope2d.assign import FOCI_TABLE_COLUMNS, compartment_map, count_table
from fociscope2d.errors import ParameterError
from fociscope2d.params import CellParams, NucleusParams
from fociscope2d.segment.cells import CellsResult
from fociscope2d.segment.nuclei import NucleiResult

from conftest import as_image, synth


def run(s, x_stop=None, **kw):
    kw.setdefault("phase", "PHASE")
    return analyze_image(as_image(s, x_stop), Params(dapi="DAPI", foci=["FOCI"], **kw))


def test_nucleus_plus_cytoplasm_equals_cell():
    r = run(synth(0), count_in="all")
    c = r.cells
    assert len(c) == 5
    assert (c.foci_foci_nucleus + c.foci_foci_cytoplasm == c.foci_foci_cell).all()
    counted = r.foci[r.foci.counted & (r.foci.compartment != "outside")]
    assert c.foci_foci_cell.sum() == len(counted)
    assert list(r.foci.columns) == FOCI_TABLE_COLUMNS


def test_only_chosen_compartments_are_counted():
    s = synth(0)
    r = run(s, count_in="nucleus")
    assert [k for k in r.cells.columns if k.startswith("foci_")] == ["foci_foci_nucleus"]
    f = r.foci
    assert set(f.excluded_reason[f.compartment == "cytoplasm"]) == {"not_selected"}
    assert set(f.excluded_reason[f.compartment == "outside"]) == {"outside"}
    assert f.counted[f.compartment == "nucleus"].all()
    assert r.summary.loc[0, "foci_unassigned"] == (~f.counted).sum()
    assert "total_cytoplasm" not in r.summary

    r2 = run(s, count_in="cytoplasm")
    assert set(r2.foci.excluded_reason[r2.foci.compartment == "nucleus"]) == {"not_selected"}
    assert [k for k in r2.cells.columns if k.startswith("foci_")] == ["foci_foci_cytoplasm"]

    r3 = run(s, count_in="cell,outside")
    assert r3.foci.counted[r3.foci.compartment == "outside"].all()
    assert r3.summary.loc[0, "total_outside"] == r3.summary.loc[0, "foci_outside_cells"] > 0


def test_without_phase_counts_nuclei_only():
    s = synth(0)
    r = run(s, phase=None)
    assert not r.has_phase and "cell_id" not in r.cells
    assert [k for k in r.cells.columns if k.startswith("foci_")] == ["foci_foci_nucleus"]
    assert set(r.foci.compartment) <= {"nucleus", "outside"}
    assert r.summary.loc[0, "foci_unassigned"] == (r.foci.compartment == "outside").sum()
    assert any("nuclei only" in n for n in r.notes)
    with pytest.raises(ParameterError, match="phase channel"):
        run(s, phase=None, count_in="cytoplasm")


def test_edge_cells_are_dropped_or_kept():
    s = synth(0)
    nx = s.image.shape[-1]
    crop = int(nx * 0.8)  # cuts through the cells on the right
    r = run(s, x_stop=crop, count_in="all")
    edge = r.foci.excluded_reason.isin(["edge_cell", "edge_nucleus"])
    assert edge.any() and not r.foci.counted[edge].any()
    assert not r.cells.touches_edge.any()
    n_drop = r.summary.loc[0, "n_dropped_edge"]
    assert n_drop >= 1 and 0 < len(r.cells) <= 5 - n_drop  # a thin cut-off cell can also fall below the minimum area

    r2 = run(s, x_stop=crop, count_in="all", cells=CellParams(drop_border=False),
             nucleus=NucleusParams(drop_border=False))
    assert r2.cells.touches_edge.any() and len(r2.cells) > len(r.cells)
    assert not r2.foci.excluded_reason.isin(["edge_cell", "edge_nucleus"]).any()


def _toy():
    """Nucleus 1 alone in cell 1; nuclei 2 and 3 share cell 2; nucleus 4 has no cell."""
    nuc2d = np.zeros((40, 80), np.int32)
    nuc2d[5:10, 5:10] = 1
    nuc2d[5:10, 30:35] = 2
    nuc2d[5:10, 45:50] = 3
    nuc2d[25:30, 65:70] = 4
    cells = np.zeros_like(nuc2d)
    cells[2:20, 2:20] = 1
    cells[2:20, 25:55] = 2
    labels = nuc2d
    nt = pd.DataFrame({"nucleus_id": [1, 2, 3, 4], "area_um2": 1.0, "y_um": 0.0, "x_um": 0.0,
                       "touches_edge": False})
    nuclei = NucleiResult(labels=labels, table=nt)
    ct = pd.DataFrame({"cell_id": [1, 2], "area_um2": [324.0, 540.0], "n_nuclei": [1, 2],
                       "nucleus_ids": ["1", "2;3"], "multinucleated": [False, True], "touches_edge": False,
                       "area_outlier": False, "y_um": 0.0, "x_um": 0.0})
    nc = pd.DataFrame({"nucleus_id": [1, 2, 3, 4], "cell_id": [1, 2, 2, 0], "no_cell": [False, False, False, True]})
    cr = CellsResult(labels=cells, table=ct, nucleus_cell=nc, method="cellpose")
    # foci: 2 in nucleus 1, 1 in cytoplasm of cell 1, 1 in nucleus 2, 1 in nucleus 3, 2 in nucleus 4, 1 outside
    pos = [(7, 7), (8, 8), (15, 15), (7, 32), (7, 47), (27, 67), (28, 68), (35, 10)]
    comp = compartment_map(labels, cells)
    rows = []
    for k, (y, x) in enumerate(pos):
        code = comp[y, x]
        nid = labels[y, x]
        cid = {1: 1, 2: 2, 3: 2, 4: 0}.get(int(nid), int(cells[y, x])) if code == 1 else int(cells[y, x])
        rows.append({"channel": "f", "focus_id": k + 1, "cell_id": cid, "nucleus_id": int(nid) if code == 1 else 0,
                     "compartment": {0: "outside", 1: "nucleus", 2: "cytoplasm"}[int(code)], "counted": code != 0})
    return nuclei, cr, pd.DataFrame(rows)


def test_multinucleated_and_no_cell_rows():
    nuclei, cr, foci = _toy()
    t = count_table("toy", foci, ["f"], nuclei, cr, Params(dapi=0, foci=[1], phase=2, count_in="all"), 1.0)
    t = t.set_index("nucleus_id")
    assert t.loc["1", "foci_f_nucleus"] == 2 and t.loc["1", "foci_f_cytoplasm"] == 1 and t.loc["1", "foci_f_cell"] == 3
    assert t.loc["2;3", "multinucleated"] and t.loc["2;3", "n_nuclei"] == 2 and t.loc["2;3", "foci_f_nucleus"] == 2
    assert t.loc["2;3", "nucleus_area_um2"] == 2.0
    alone = t.loc["4"]
    assert alone.no_cell and pd.isna(alone.cell_id) and alone.foci_f_nucleus == 2
    assert pd.isna(alone.foci_f_cytoplasm) and pd.isna(alone.foci_f_cell)
