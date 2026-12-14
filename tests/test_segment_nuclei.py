import numpy as np
import pytest

from fociscope2d.params import NucleusParams
from fociscope2d.segment import segment_nuclei
from fociscope2d.synthetic import TOUCHING_NUCLEI


def _match(pred: np.ndarray, gt: np.ndarray) -> dict[int, float]:
    """Best IoU of each ground-truth label against predicted labels."""
    out = {}
    for g in range(1, int(gt.max()) + 1):
        gm = gt == g
        ids, counts = np.unique(pred[gm], return_counts=True)
        best = 0.0
        for i, c in zip(ids, counts, strict=True):
            if i == 0:
                continue
            best = max(best, c / (gm | (pred == i)).sum())
        out[g] = best
    return out


@pytest.mark.parametrize("threshold", ["local", "otsu"])
def test_finds_all_nuclei_and_splits_touching_pair(syn, threshold):
    res = segment_nuclei(syn.dapi, syn.pixel_um, NucleusParams(threshold=threshold))
    assert len(res.table) == 5
    iou = _match(res.labels, syn.nuclei)
    # the local threshold draws evenly bright nuclei tighter than otsu does
    assert min(iou.values()) > (0.8 if threshold == "otsu" else 0.65), iou
    # the touching pair ends up in two different labels
    a, b = TOUCHING_NUCLEI
    la = np.bincount(res.labels[syn.nuclei == a]).argmax()
    lb = np.bincount(res.labels[syn.nuclei == b]).argmax()
    assert la != lb and la > 0 and lb > 0


def test_border_nuclei_dropped_or_flagged(syn):
    x_cut = int(round(11.0 / syn.pixel_um[1]))  # cuts through nucleus 1 (centre x = 12 um)
    dapi = syn.dapi[:, x_cut:]
    dropped = segment_nuclei(dapi, syn.pixel_um, NucleusParams(drop_border=True))
    kept = segment_nuclei(dapi, syn.pixel_um, NucleusParams(drop_border=False))
    assert dropped.n_dropped_edge >= 1 and not dropped.table.touches_edge.any()
    assert len(kept.table) == len(dropped.table) + dropped.n_dropped_edge
    assert kept.table.touches_edge.sum() == dropped.n_dropped_edge


def test_min_area(syn):
    big = NucleusParams(min_area_um2=200.0)
    assert len(segment_nuclei(syn.dapi, syn.pixel_um, big).table) == 0


def test_empty_image():
    img = np.random.default_rng(0).normal(100, 1, (64, 64)).astype(np.float32)
    res = segment_nuclei(img, (0.2, 0.2), NucleusParams(min_area_um2=20))
    assert len(res.table) <= 1  # thresholding pure noise gives speckle, removed by the size filter


def test_needs_a_single_image():
    with pytest.raises(ValueError, match=r"\(Y, X\)"):
        segment_nuclei(np.zeros((2, 8, 8)), (0.2, 0.2))
