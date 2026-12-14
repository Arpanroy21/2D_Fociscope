"""One file per channel: grouping by file name endings, reading, and batches."""

from pathlib import Path

import numpy as np
import pytest
import tifffile

from fociscope2d import Params, analyze_batch, analyze_image, cli
from fociscope2d.errors import ParameterError, ReaderError
from fociscope2d.io import find_channel_files, group_channel_files, read_image

from conftest import synth


def write(path, plane, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, plane, ome=True, metadata={"axes": "YX", "PhysicalSizeY": 0.15, "PhysicalSizeX": 0.15},
                     photometric="minisblack", **kw)


def split(s, folder, name):
    """Write a synthetic image as one file per channel."""
    data = np.clip(np.round(s.image), 0, 65535).astype(np.uint16)
    for tag, plane in zip(("DAPI", "DsRed"), data[:2], strict=True):
        write(folder / f"{name}_{tag}.ome.tif", plane)


def params(**kw):
    return Params(dapi="DAPI", foci=["DsRed"], channel_files="DAPI, DsRed", **kw)


def test_separate_files_give_the_same_counts_as_one_file(tmp_path):
    s = synth(0, with_phase=False)
    split(s, tmp_path / "in", "cell1")
    together = analyze_image(s.save_tiff(tmp_path / "both.ome.tif"), Params(dapi="DAPI", foci=["FOCI"]))
    res = analyze_batch(tmp_path / "in", params(), tmp_path / "out")
    assert list(res.summary.image) == ["cell1"] and not res.failed
    assert res.summary.total_nucleus[0] == together.summary.total_nucleus[0] > 0


def test_grouping_names_and_problems(tmp_path):
    files = [tmp_path / n for n in ("a_DAPI.tif", "a_dsred.tif", "img-1-DAPI.tif", "img-1-DsRed.tif",
                                    "lonely_DAPI.tif", "notes.tif", "sub/DAPI.tif", "sub/DsRed.tif")]
    sets, problems = group_channel_files(files, ["DAPI", "DsRed"])
    assert sorted(x.name for x in sets) == ["a", "img-1", "sub"]
    assert [t for t, _ in sets[0].files] == ["DAPI", "DsRed"]
    why = {Path(k).name: v for k, v in problems.items()}
    assert why["lonely"] == "no file ending in DsRed" and "does not end in" in why["notes.tif"]


def test_colour_exports_and_size_mismatch(tmp_path):
    blue = np.zeros((20, 30, 3), np.uint8)
    blue[5:9, 5:9, 2] = 200
    tifffile.imwrite(tmp_path / "c_DAPI.tif", blue, photometric="rgb")
    write(tmp_path / "c_DsRed.ome.tif", np.ones((20, 30), np.uint16))
    (source,), _ = group_channel_files(sorted(tmp_path.glob("c_*")), ["DAPI", "DsRed"])
    im = read_image(source)
    assert im.shape == (2, 20, 30) and im.channel(0).max() == 200 and any("colour" in n for n in im.notes)
    write(tmp_path / "c_DsRed.ome.tif", np.ones((21, 30), np.uint16))
    with pytest.raises(ReaderError, match="pixels but"):
        read_image(source)


def test_no_matching_files_is_an_error(tmp_path):
    write(tmp_path / "x.ome.tif", np.ones((20, 30), np.uint16))
    with pytest.raises(ParameterError, match="No complete set"):
        analyze_batch(tmp_path, params(), tmp_path / "out")
    with pytest.raises(ParameterError, match="at least two"):
        Params(dapi="DAPI", foci=["DsRed"], channel_files="DAPI").validate()


def test_command_line_and_incomplete_sets(tmp_path, capsys):
    split(synth(0, with_phase=False), tmp_path / "in", "cell1")
    write(tmp_path / "in" / "cell2_DAPI.ome.tif", np.ones((20, 30), np.uint16))
    code = cli.main(["run", str(tmp_path / "in"), "--channel-files", "DAPI,DsRed", "--dapi", "DAPI",
                     "--foci", "DsRed", "--out", str(tmp_path / "out"), "-q"])
    out = capsys.readouterr()
    assert code == 1 and "1 image(s) analysed" in out.out and "cell2: no file ending in DsRed" in out.err


def test_channels_are_found_from_the_names(tmp_path):
    def found(*names):
        for n in names:
            write(tmp_path / n, np.ones((20, 30), np.uint16))
        labels, single = find_channel_files([tmp_path / n for n in names])
        return labels, single

    assert found("C1.ome.tif", "C2.ome.tif") == (["C1", "C2"], None)
    assert found("a_DAPI.ome.tif", "a_red.ome.tif", "b_DAPI.ome.tif", "b_red.ome.tif") == (["DAPI", "red"], None)
    labels, _ = found("C1-a.ome.tif", "C2-a.ome.tif", "C1-b.ome.tif", "C2-b.ome.tif")  # Fiji
    assert labels == ["C1", "C2"]
    sets, problems = group_channel_files(sorted(tmp_path.glob("C?-?.ome.tif")), labels)
    assert [x.name for x in sets] == ["a", "b"] and not problems
    labels, single = found("nuclei.ome.tif", "spots.ome.tif")
    assert labels == ["nuclei", "spots"] and single is None  # bare names are endings too
    labels, single = found("blue one.ome.tif", "red.ome.tif")  # no pattern: taken as one image
    assert labels == ["blue one", "red"] and single is not None
