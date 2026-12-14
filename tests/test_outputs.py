"""Brief item (g): every expected file exists and the CSV columns match the documented schemas."""

import json

import pandas as pd
import pytest
import tifffile

from fociscope2d import Params, analyze_batch, analyze_image, write_outputs
from fociscope2d.assign import CELL_BASE_COLUMNS, FOCI_TABLE_COLUMNS, NUCLEUS_BASE_COLUMNS

from conftest import as_image, synth

SUMMARY_PHASE = ["image", "channel", "n_nuclei", "n_cells", "n_dropped_edge", "n_multinucleated", "count_in",
                 "total_nucleus", "mean_nucleus_per_cell", "median_nucleus_per_cell",
                 "total_cytoplasm", "mean_cytoplasm_per_cell", "median_cytoplasm_per_cell",
                 "foci_outside_cells", "foci_unassigned", "drop_border_nuclei", "drop_border_cells", "n_warnings"]


def params(**kw):
    kw.setdefault("phase", "PHASE")
    return Params(dapi="DAPI", foci=["FOCI"], **kw)


def test_write_outputs_with_phase(tmp_path):
    s = synth(0)
    r = analyze_image(as_image(s), params(count_in="nucleus,cytoplasm"))
    out = write_outputs(r, tmp_path / "run")
    img = out / "image"
    for name in ("cells_counts.csv", "foci_table.csv", "nuclei_labels.tif", "cells_labels.tif"):
        assert (img / name).is_file(), name
    cells = pd.read_csv(img / "cells_counts.csv")
    assert list(cells.columns) == CELL_BASE_COLUMNS + ["foci_foci_nucleus", "foci_foci_cytoplasm"]
    assert list(pd.read_csv(img / "foci_table.csv").columns) == FOCI_TABLE_COLUMNS
    assert list(pd.read_csv(out / "summary.csv").columns) == SUMMARY_PHASE
    meta = json.loads((out / "params.json").read_text())
    assert Params.from_json(out / "params.json").to_dict() == r.params.to_dict()
    assert meta["run"]["count_in"] == ["nucleus", "cytoplasm"]
    assert meta["run"]["images"][0]["pixel_um"] == list(s.pixel_um) and "numpy" in meta["run"]["dependencies"]
    with tifffile.TiffFile(img / "nuclei_labels.tif") as tf:
        lab = tf.asarray()
        assert lab.shape == s.nuclei.shape and tf.imagej_metadata["unit"] == "um"
    assert tifffile.imread(img / "cells_labels.tif").shape == s.cells.shape


def test_write_outputs_without_phase(tmp_path):
    r = analyze_image(as_image(synth(0)), params(phase=None))
    out = write_outputs(r, tmp_path)
    assert not (out / "image" / "cells_counts.csv").exists()
    assert not (out / "image" / "cells_labels.tif").exists()
    assert list(pd.read_csv(out / "image" / "nuclei_counts.csv").columns) == NUCLEUS_BASE_COLUMNS + [
        "foci_foci_nucleus"]


def test_run_log_keeps_console_level(tmp_path, caplog):
    import logging

    from fociscope2d.outputs import run_log

    lg = logging.getLogger("fociscope2d.test")
    with caplog.at_level(logging.WARNING, logger="fociscope2d"), run_log(tmp_path) as path:
        lg.info("only in the file")
        lg.warning("in both")
    text = path.read_text()
    assert "only in the file" in text and "in both" in text
    assert [r.getMessage() for r in caplog.records] == ["in both"]


def test_batch_on_a_folder(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    synth(0).save_tiff(src / "a.ome.tif")
    synth(1).save_tiff(src / "b.ome.tif")
    (src / "broken.tif").write_bytes(b"not a tiff")
    (src / "notes.txt").write_text("ignored")
    res = analyze_batch(src, params(count_in="all"), tmp_path / "results")
    assert res.run_dir.parent == tmp_path / "results" and res.run_dir.name.startswith("fociscope2d_")
    assert list(res.summary.image) == ["a", "b"]
    assert list(res.failed) == [str(src / "broken.tif")]
    for name in ("a", "b"):
        assert (res.run_dir / name / "cells_counts.csv").is_file()
    log = (res.run_dir / "run.log").read_text()
    assert "broken.tif" in log and "a: done" in log
    meta = json.loads((res.run_dir / "params.json").read_text())
    assert [i["image"] for i in meta["run"]["images"]] == ["a", "b"] and meta["run"]["failed"]
    assert pd.read_csv(res.run_dir / "summary.csv").shape[0] == 2


@pytest.mark.parametrize("phase", ["PHASE", None])
def test_image_without_foci(tmp_path, phase):
    """An image with no foci gives zero counts and every output file, not an error."""
    s = synth(0, focus_scale=0.0)
    p = params(phase=phase, count_in="all" if phase else None)
    r = analyze_image(as_image(s), p)
    assert len(r.foci) == 0
    count_cols = [c for c in r.cells.columns if c.startswith("foci_")]
    assert count_cols and (r.cells[count_cols].fillna(0) == 0).all().all()
    assert int(r.summary.foci_unassigned.iloc[0]) == 0
    out = write_outputs(r, tmp_path / "run")
    assert list(pd.read_csv(out / "image" / "foci_table.csv").columns) == FOCI_TABLE_COLUMNS
    assert (out / "image" / "overlay_foci.png").exists()


def test_folder_batch_includes_subfolders_and_skips_results(tmp_path):
    s = synth(0)
    data = tmp_path / "data"
    for condition in ("treated", "control"):
        (data / condition).mkdir(parents=True)
        s.save_tiff(data / condition / "field.ome.tif")
    p = params(count_in="nucleus")
    first = analyze_batch(data, p, data / "results")
    assert list(first.summary.folder) == ["control", "treated"]
    assert (first.run_dir / "treated" / "field" / "foci_table.csv").exists()
    # results now sit inside the chosen folder; a second run must not pick up their label images
    assert len(analyze_batch(data, p, data / "results").summary) == 2
