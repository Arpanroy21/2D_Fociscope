import pytest

from fociscope2d.errors import ParameterError
from fociscope2d.params import Params, parse_count_in


def test_parse_count_in_all_and_order():
    assert parse_count_in("all") == ("nucleus", "cytoplasm", "cell")
    assert parse_count_in("cell, nucleus") == ("nucleus", "cell")
    assert parse_count_in(["outside", "all"]) == ("nucleus", "cytoplasm", "cell", "outside")
    with pytest.raises(ParameterError, match="Unknown compartment"):
        parse_count_in("nuclei")


def test_no_phase_defaults_to_nucleus_only():
    p = Params(dapi=0, foci=[1])
    p.validate()
    assert p.count_in == ("nucleus",)


def test_no_phase_rejects_other_compartments():
    p = Params(dapi=0, foci=[1], count_in="nucleus,cytoplasm")
    with pytest.raises(ParameterError, match="phase channel"):
        p.validate()


def test_phase_requires_explicit_count_in():
    p = Params(dapi=0, foci=[1], phase=2)
    with pytest.raises(ParameterError, match="--count-in"):
        p.validate()
    Params(dapi=0, foci=[1], phase=2, count_in="cell").validate()


def test_missing_channels_and_duplicates():
    with pytest.raises(ParameterError, match="--dapi"):
        Params(foci=[1]).validate()
    with pytest.raises(ParameterError, match="--foci"):
        Params(dapi=0).validate()
    with pytest.raises(ParameterError, match="twice"):
        Params(dapi=0, foci=[0]).validate()


def test_channel_specs_normalised():
    p = Params(dapi="2", foci="GFP", phase=" 0 ")
    assert p.dapi == 2 and p.foci == ["GFP"] and p.phase == 0


def test_json_round_trip(tmp_path):
    p = Params(dapi="DAPI", foci=[1, "RFP"], phase=0, count_in="all,outside", pixel_size_um=(0.1, 0.1))
    p.detection.snr_min_cytoplasm = 3.5
    p.output.label_images = False
    p.cells.cellpose_diameter_um = 30.0
    f = tmp_path / "params.json"
    p.to_json(f, fociscope2d_version="x")
    q = Params.from_json(f)
    assert q == p
    assert q.to_dict() == p.to_dict()


def test_from_dict_unknown_key():
    with pytest.raises(ParameterError, match="Unknown parameter"):
        Params.from_dict({"params": 1, "dapi": 0})
    with pytest.raises(ParameterError, match="detection"):
        Params.from_dict({"detection": {"snr": 2}})


def test_set_value_coerces_types():
    p = Params(dapi=0, foci=[1])
    p.set_value("detection.snr_min", "3")
    p.set_value("nucleus.drop_border", "false")
    p.set_value("cells.cellpose_diameter_um", "25")
    p.set_value("detection.snr_min_nucleus", "4.5")
    p.set_value("performance.tile_px", "256")
    assert p.detection.snr_min == 3.0 and p.nucleus.drop_border is False
    assert p.cells.cellpose_diameter_um == 25 and p.detection.snr_min_nucleus == 4.5
    assert p.performance.tile_px == 256
    with pytest.raises(ParameterError):
        p.set_value("detection.nope", "1")
    with pytest.raises(ParameterError):
        p.set_value("detection.snr_min", "abc")


def test_validate_choices():
    p = Params(dapi=0, foci=[1])
    p.nucleus.threshold = "magic"
    with pytest.raises(ParameterError, match="nucleus.threshold"):
        p.validate()
    p = Params(dapi=0, foci=[1])
    p.detection.diameter_min_um = 2.0
    with pytest.raises(ParameterError, match="diameter"):
        p.validate()


def test_snr_for_compartment():
    p = Params(dapi=0, foci=[1])
    p.detection.snr_min_cytoplasm = 4.0
    assert p.detection.snr_for("cytoplasm") == 4.0
    assert p.detection.snr_for("nucleus") == p.detection.snr_min
