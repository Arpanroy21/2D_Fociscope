import numpy as np
from scipy import ndimage as ndi

from fociscope2d.io import read_image
from fociscope2d.synthetic import TOUCHING_NUCLEI, make_synthetic

from conftest import synth


def _index(row, pixel):
    return tuple(int(np.clip(round(v / s), 0, None)) for v, s in zip((row.y_um, row.x_um), pixel, strict=True))


def test_shapes_and_channels(syn):
    c, y, x = syn.image.shape
    assert syn.channel_names == ["DAPI", "FOCI", "PHASE"] and c == 3
    assert syn.nuclei.shape == (y, x) and syn.cells.shape == (y, x)
    assert set(np.unique(syn.nuclei)) == {0, 1, 2, 3, 4, 5}


def test_deterministic():
    a = make_synthetic(3, pixel_um=(0.25, 0.25))
    b = make_synthetic(3, pixel_um=(0.25, 0.25))
    np.testing.assert_array_equal(a.image, b.image)
    assert a.foci.equals(b.foci)


def test_ground_truth_compartments_are_consistent(syn):
    for row in syn.foci.itertuples():
        y, x = _index(row, syn.pixel_um)
        y, x = min(y, syn.nuclei.shape[0] - 1), min(x, syn.nuclei.shape[1] - 1)
        if row.compartment == "nucleus":
            assert syn.nuclei[y, x] == row.cell_id > 0
        elif row.compartment == "cytoplasm":
            assert syn.cells[y, x] == row.cell_id > 0 and not syn.nuclei[y, x]
        else:
            assert syn.cells[y, x] == 0 and row.cell_id == 0
    counts = syn.counts()
    assert (counts["nucleus"] >= 6).all() and (counts["cytoplasm"] >= 4).all()
    assert (counts["cell"] == counts["nucleus"] + counts["cytoplasm"]).all()
    assert (syn.foci.compartment == "outside").sum() == 6


def test_touching_nuclei_and_cells(syn):
    a, b = TOUCHING_NUCLEI
    grown = ndi.binary_dilation(syn.nuclei == a, iterations=1)
    assert (syn.nuclei[grown] == b).any()
    grown_cell = ndi.binary_dilation(syn.cells == a, iterations=1)
    assert (syn.cells[grown_cell] == b).any()


def test_minimum_separation(syn):
    p = syn.foci[["y_um", "x_um"]].to_numpy()
    d = np.linalg.norm(p[:, None] - p[None], axis=2) + np.eye(len(p)) * 1e9
    assert d.min() >= 0.6 - 1e-9


def test_no_foci_option():
    s = synth(1, focus_scale=0.0, with_phase=False)
    assert s.channel_names == ["DAPI", "FOCI"]
    assert (s.foci.amplitude == 0).all()


def test_save_and_read_back(tmp_path, syn):
    p = syn.save_tiff(tmp_path / "syn.ome.tif")
    im = read_image(p)
    assert im.channel_names == syn.channel_names
    np.testing.assert_allclose(im.pixel_um, syn.pixel_um, rtol=1e-6)
    np.testing.assert_allclose(im.channel(1), np.clip(np.round(syn.foci_image), 0, 65535))


def test_no_nucleus_cell():
    s = synth(2, no_nucleus_cell=True)
    assert (s.cells == 99).any()
    assert not ((s.cells == 99) & (s.nuclei > 0)).any()
