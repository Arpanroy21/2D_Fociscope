import functools

import numpy as np
import pandas as pd
import pytest

from fociscope2d.detect import _gate, detect_foci
from fociscope2d.evaluate import match_foci
from fociscope2d.params import DetectionParams, PerformanceParams
from fociscope2d.synthetic import make_synthetic

YX = ["y_um", "x_um"]


@functools.lru_cache(maxsize=8)
def full(seed=0, **kw):
    """Default-pixel synthetic image (0.13 um): the accuracy tests need realistic sampling."""
    return make_synthetic(seed, with_phase=False, **kw)


def test_accuracy_at_snr8_and_no_double_counts():
    s = full(0, snr=8.0)
    r = detect_foci(s.foci_image, s.pixel_um)
    m = match_foci(r.table[YX].to_numpy(), s.foci[YX].to_numpy())
    assert m.precision >= 0.95 and m.recall >= 0.80, (m.precision, m.recall)
    assert m.double_counts == 0


def test_localisation():
    s = full(0, snr=12.0)
    r = detect_foci(s.foci_image, s.pixel_um)
    pred, true = r.table[YX].to_numpy(), s.foci[YX].to_numpy()
    m = match_foci(pred, true)
    d = pred[m.pairs[:, 0]] - true[m.pairs[:, 1]]
    assert np.median(np.hypot(d[:, 0], d[:, 1])) < 0.05


@pytest.mark.parametrize("snr", [8.0, 20.0])
def test_no_foci_in_empty_image(snr):
    s = full(5, snr=snr, focus_scale=0.0)
    assert len(detect_foci(s.foci_image, s.pixel_um).table) == 0


def test_one_spot_detected_once():
    rng = np.random.default_rng(1)
    pix = (0.1, 0.1)
    img = rng.poisson(200, (64, 64)).astype(np.float32)
    y, x = np.ogrid[:64, :64]
    img += 400 * np.exp(-(((y - 32) * pix[0]) ** 2 + ((x - 32) * pix[1]) ** 2) / (2 * 0.15 ** 2))
    r = detect_foci(img, pix, DetectionParams())
    assert len(r.table) == 1
    f = r.table.iloc[0]
    assert abs(f.y_px - 32) < 0.5 and abs(f.x_px - 32) < 0.5 and 0.02 < f.area_um2 < 0.5


def test_bright_edge_rows_are_not_foci():
    rng = np.random.default_rng(2)
    img = rng.normal(1000, 20, (200, 200)).astype(np.float32)
    img[:3] += np.array([1000, 700, 400], np.float32)[:, None]  # camera-style bright top rows
    r = detect_foci(img, (0.16, 0.16))
    assert len(r.table) == 0
    assert any("image edge" in n for n in r.notes)


def test_tiling_does_not_change_result():
    s = full(1, snr=8.0)
    a = detect_foci(s.foci_image, s.pixel_um, performance=PerformanceParams(tile_px=96)).table
    b = detect_foci(s.foci_image, s.pixel_um, performance=PerformanceParams(tile_px=4096)).table
    pd.testing.assert_frame_equal(a, b)


def test_per_compartment_threshold():
    s = full(0, snr=12.0)
    comp = np.zeros(s.nuclei.shape, np.uint8)
    comp[s.cells > 0] = 2
    comp[s.nuclei > 0] = 1
    base = detect_foci(s.foci_image, s.pixel_um, compartments=comp).table
    strict = detect_foci(s.foci_image, s.pixel_um, DetectionParams(snr_min_cytoplasm=1e9), compartments=comp).table

    def codes(t):
        p = t[["y_px", "x_px"]].round().astype(int).to_numpy()
        return comp[tuple(p.T)]

    assert (codes(base) == 2).sum() > 10
    assert (codes(strict) == 2).sum() == 0
    assert (codes(strict) == 1).sum() == (codes(base) == 1).sum()


def test_brightness_gate_splits_two_populations():
    rng = np.random.default_rng(0)
    peaks = np.r_[rng.normal(100, 10, 40), rng.normal(3000, 300, 60)] + 50
    t = pd.DataFrame({"peak_intensity": peaks, "local_background": 50.0, "gated": False})
    thr, msg = _gate(t)
    assert t.gated.sum() == 40 and 100 < thr < 3000 and "40" in msg
    small = t.head(5).copy()
    assert _gate(small)[0] is None
