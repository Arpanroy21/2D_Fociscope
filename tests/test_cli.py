"""Brief item (f): the compartment refusal / prompt, nucleus-only runs, and the other CLI paths."""

import io
import json

import pytest

from fociscope2d import cli

from conftest import synth

FAST = ["-q"]


@pytest.fixture(scope="module")
def image(tmp_path_factory):
    return synth(0).save_tiff(tmp_path_factory.mktemp("img") / "cells.ome.tif")


def run_dir(out):
    (d,) = list(out.glob("fociscope2d_*"))
    return d


def test_phase_without_count_in_is_refused(image, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_is_interactive", lambda: False)
    code = cli.main(["run", str(image), "--dapi", "DAPI", "--foci", "FOCI", "--phase", "PHASE",
                     "--out", str(tmp_path), *FAST])
    assert code == 2
    assert cli.COUNT_IN_REQUIRED in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_interactive_prompt(image, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_is_interactive", lambda: True)
    monkeypatch.setattr("sys.stdin", io.StringIO("\n9\n1, 2\n"))  # empty and invalid answers are asked again
    code = cli.main(["run", str(image), "--dapi", "DAPI", "--foci", "FOCI", "--phase", "PHASE",
                     "--out", str(tmp_path), *FAST])
    out = capsys.readouterr().out
    assert code == 0 and out.count("count in:") == 3
    meta = json.loads((run_dir(tmp_path) / "params.json").read_text())
    assert meta["params"]["count_in"] == ["nucleus", "cytoplasm"]


def test_without_phase_counts_nuclei_only(image, tmp_path, capsys):
    code = cli.main(["run", str(image), "--dapi", "DAPI", "--foci", "FOCI", "--out", str(tmp_path)])
    assert code == 0
    d = run_dir(tmp_path) / "cells"
    assert (d / "nuclei_counts.csv").is_file() and not (d / "cells_counts.csv").exists()
    assert "nuclei only" in capsys.readouterr().err
    assert "nuclei only" in (run_dir(tmp_path) / "run.log").read_text()


def test_cytoplasm_without_phase_is_an_error(image, tmp_path, capsys):
    code = cli.main(["run", str(image), "--dapi", "DAPI", "--foci", "FOCI", "--count-in", "cytoplasm",
                     "--out", str(tmp_path), *FAST])
    assert code == 2 and "phase channel" in capsys.readouterr().err


def test_unknown_channel_lists_the_channels(image, tmp_path, capsys):
    code = cli.main(["run", str(image), "--dapi", "DAPI", "--foci", "GFP", "--out", str(tmp_path), *FAST])
    err = capsys.readouterr().err
    assert code == 2 and "'GFP' not found" in err and "1=FOCI" in err


def test_params_file_and_set(image, tmp_path):
    first = tmp_path / "a"
    assert cli.main(["run", str(image), "--dapi", "0", "--foci", "1", "--phase", "2", "--count-in", "all",
                     "--out", str(first), *FAST]) == 0
    saved = run_dir(first) / "params.json"
    second = tmp_path / "b"
    assert cli.main(["run", str(image), "--params", str(saved), "--set", "detection.snr_min=3",
                     "--keep-border-cells", "--out", str(second), "-q"]) == 0
    p = json.loads((run_dir(second) / "params.json").read_text())["params"]
    assert p["detection"]["snr_min"] == 3.0 and p["cells"]["drop_border"] is False
    assert p["count_in"] == ["nucleus", "cytoplasm", "cell"] and p["dapi"] == 0


def test_bad_set_and_info(image, tmp_path, capsys):
    assert cli.main(["run", str(image), "--dapi", "0", "--foci", "1", "--set", "snr_min",
                     "--out", str(tmp_path), "-q"]) == 2
    assert "KEY=VALUE" in capsys.readouterr().err
    assert cli.main(["info", str(image)]) == 0
    out = capsys.readouterr().out
    assert "0  DAPI" in out and "1  FOCI" in out and "pixel (um):  y 0.15" in out


def test_main_restores_the_logger(image, tmp_path):
    import logging

    lg = logging.getLogger("fociscope2d")
    before = (list(lg.handlers), lg.level, lg.propagate)
    cli.main(["run", str(image), "--dapi", "0", "--foci", "1", "--out", str(tmp_path), *FAST])
    assert (list(lg.handlers), lg.level, lg.propagate) == before
