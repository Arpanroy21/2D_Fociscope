"""Brief item (a): counts against ground truth, per compartment.

Tolerances come from measurements on 4 seeds (see README). Precision stays at 1.0; the error is
undercounting in nuclei, where "SNR" is defined and dim foci (log-normal brightness) are missed.
"""

import functools

import numpy as np

from fociscope2d import Params, analyze_image
from fociscope2d.evaluate import match_foci
from fociscope2d.synthetic import make_synthetic

from conftest import as_image

YX = ["y_um", "x_um"]


@functools.lru_cache(maxsize=4)
def run(seed, snr):
    s = make_synthetic(seed, snr=snr)  # default 0.13 um pixels: realistic sampling for accuracy
    return s, analyze_image(as_image(s), Params(dapi="DAPI", foci=["FOCI"], phase="PHASE", count_in="all"))


def rel_err(r, s, comp):
    pred = int(r.cells[f"foci_foci_{comp}"].sum())
    true = int(s.counts()[comp].sum())
    return (pred - true) / true


def test_counts_per_compartment_snr12():
    s, r = run(0, 12.0)
    assert -0.20 <= rel_err(r, s, "nucleus") <= 0.05   # measured -0.09 to -0.16
    assert abs(rel_err(r, s, "cytoplasm")) <= 0.10      # measured -0.03 to +0.05
    assert abs(rel_err(r, s, "cell")) <= 0.12           # measured -0.06 to -0.08


def test_detection_and_assignment_snr8():
    s, r = run(0, 8.0)
    m = match_foci(r.foci[YX].to_numpy(), s.foci[YX].to_numpy())
    assert m.precision >= 0.95 and m.recall >= 0.82     # measured P 1.000, R 0.848 to 0.872
    agree = r.foci.compartment.to_numpy()[m.pairs[:, 0]] == s.foci.compartment.to_numpy()[m.pairs[:, 1]]
    assert agree.mean() >= 0.95                         # measured 0.976 to 1.000
    assert -0.32 <= rel_err(r, s, "nucleus") <= 0.05    # measured -0.18 to -0.27
    assert abs(rel_err(r, s, "cytoplasm")) <= 0.12      # measured -0.08 to 0.00


def test_per_cell_counts_follow_truth():
    s, r = run(0, 12.0)
    truth = s.counts()
    gt_nuc = s.nuclei
    for _, row in r.cells.iterrows():
        n = int(row.nucleus_id)
        g = int(np.bincount(gt_nuc[r.nuclei.labels == n]).argmax())
        assert abs(row.foci_foci_cell - truth.loc[g, "cell"]) <= max(3, 0.2 * truth.loc[g, "cell"])
