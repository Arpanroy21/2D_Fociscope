import numpy as np
import pytest
import tifffile

from fociscope2d.errors import ChannelError, MetadataError, ReaderError
from fociscope2d.io import read_image, read_metadata, resolve_channel


@pytest.fixture
def cyx():
    rng = np.random.default_rng(0)
    return rng.integers(0, 4000, size=(2, 16, 20), dtype=np.uint16)


def test_imagej_hyperstack(tmp_path, cyx):
    p = tmp_path / "ij.tif"
    tifffile.imwrite(p, cyx, imagej=True, resolution=(1 / 0.1, 1 / 0.1), metadata={"axes": "CYX", "unit": "um"})
    im = read_image(p)
    assert im.shape == (2, 16, 20)
    np.testing.assert_allclose(im.pixel_um, (0.1, 0.1), rtol=1e-4)
    np.testing.assert_array_equal(im.channel(1), cyx[1].astype(np.float32))
    assert im.channel(0).dtype == np.float32


def test_ome_tiff_names_and_pixel_size(tmp_path, cyx):
    p = tmp_path / "a.ome.tif"
    tifffile.imwrite(p, cyx, ome=True, photometric="minisblack", metadata={
        "axes": "CYX", "PhysicalSizeX": 0.2, "PhysicalSizeY": 0.2, "Channel": {"Name": ["DAPI", "GFP"]}})
    im = read_image(p)
    assert im.channel_names == ["DAPI", "GFP"]
    np.testing.assert_allclose(im.pixel_um, (0.2, 0.2))
    np.testing.assert_array_equal(np.asarray(im.data), cyx)
    assert resolve_channel("gfp", im.channel_names) == 1


def test_ome_nanometre_units(tmp_path):
    p = tmp_path / "nm.ome.tif"
    tifffile.imwrite(p, np.zeros((8, 8), np.uint16), ome=True, metadata={
        "axes": "YX", "PhysicalSizeX": 65.0, "PhysicalSizeXUnit": "nm", "PhysicalSizeY": 65.0,
        "PhysicalSizeYUnit": "nm"})
    np.testing.assert_allclose(read_image(p).pixel_um, (0.065, 0.065))


def test_time_axis_takes_first_point(tmp_path):
    p = tmp_path / "t.ome.tif"
    d = np.zeros((2, 2, 8, 8), np.uint16)
    d[1] = 7
    tifffile.imwrite(p, d, ome=True, metadata={"axes": "TCYX"})
    im = read_image(p)
    assert im.shape == (2, 8, 8)
    assert np.asarray(im.data).max() == 0
    assert any("axis T" in n for n in im.notes)


def test_several_planes_are_refused(tmp_path):
    p = tmp_path / "planes.ome.tif"
    tifffile.imwrite(p, np.zeros((5, 2, 8, 8), np.uint16), ome=True, metadata={"axes": "ZCYX"})
    with pytest.raises(ReaderError, match="5 image planes"):
        read_image(p)


def test_plain_tiff_without_metadata(tmp_path):
    p = tmp_path / "plain.tif"
    tifffile.imwrite(p, np.ones((8, 8), np.uint16), photometric="minisblack", metadata=None)
    im = read_image(p)
    assert im.shape == (1, 8, 8)
    with pytest.raises(MetadataError, match="--pixel-size"):
        im.require_pixel()
    assert im.require_pixel((0.1, 0.1)) == (0.1, 0.1)


def test_unknown_axis_order_needs_axes(tmp_path, cyx):
    p = tmp_path / "plain2.tif"
    tifffile.imwrite(p, cyx, photometric="minisblack", metadata={})  # shape stored, axes unknown
    with pytest.raises(ReaderError, match="--axes"):
        read_image(p)
    im = read_image(p, axes="CYX")
    assert im.shape == (2, 16, 20)
    np.testing.assert_array_equal(im.channel(0), cyx[0])


def test_rgb_samples_become_channels(tmp_path):
    p = tmp_path / "rgb.tif"
    tifffile.imwrite(p, np.zeros((8, 8, 3), np.uint8), photometric="rgb")
    assert read_image(p).shape == (3, 8, 8)


def test_errors(tmp_path):
    with pytest.raises(ReaderError, match="not found"):
        read_image(tmp_path / "missing.tif")
    bad = tmp_path / "x.png"
    bad.write_bytes(b"x")
    with pytest.raises(ReaderError, match="unsupported"):
        read_image(bad)
    with pytest.raises(ChannelError, match="0=DAPI"):
        resolve_channel("RFP", ["DAPI", "GFP"])
    with pytest.raises(ChannelError, match="does not exist"):
        resolve_channel(5, ["DAPI", "GFP"], role="foci")


def test_missing_optional_reader(tmp_path, monkeypatch):
    import fociscope2d.io.vendor as vendor

    def fail(name):
        raise ImportError(name)

    monkeypatch.setattr(vendor.importlib, "import_module", fail)
    f = tmp_path / "a.nd2"
    f.write_bytes(b"0")
    with pytest.raises(ReaderError, match=r"fociscope2d\[nd2\]"):
        read_image(f)


def test_read_metadata(tmp_path, cyx):
    p = tmp_path / "ij.tif"
    tifffile.imwrite(p, cyx, imagej=True, metadata={"axes": "CYX"})
    meta = read_metadata(p)
    assert meta["channels"] == 2 and meta["y"] == 16 and meta["channel_names"] == ["C0", "C1"]
