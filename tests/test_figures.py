"""Brief item (g), figures: every chosen figure is written and readable; options switch them on and off."""

from matplotlib.image import imread

from fociscope2d import Params, analyze_image, write_outputs

from conftest import as_image, synth


def run(tmp_path, **kw):
    kw.setdefault("phase", "PHASE")
    kw.setdefault("count_in", "nucleus,cytoplasm" if kw["phase"] else None)
    s = synth(0)
    r = analyze_image(as_image(s), Params(dapi="DAPI", foci=["FOCI"], **kw))
    return s, write_outputs(r, tmp_path) / "image"


def test_all_figures(tmp_path):
    s, out = run(tmp_path)
    for name in ("overlay_foci.png", "phase_cells.png", "brightness_foci.png"):
        img = imread(out / name)
        assert img.ndim == 3 and min(img.shape[:2]) > 200, name
    # the overlay is at least one output pixel per image pixel, plus a header band on top
    ov = imread(out / "overlay_foci.png")
    assert ov.shape[1] >= s.foci_image.shape[1] and ov.shape[0] > ov.shape[1]


def test_no_phase_panel_without_phase(tmp_path):
    _, out = run(tmp_path, phase=None)
    names = {p.name for p in out.iterdir()}
    assert {"overlay_foci.png", "brightness_foci.png"} <= names and "phase_cells.png" not in names
