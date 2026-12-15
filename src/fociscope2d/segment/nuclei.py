"""Nucleus segmentation on the DAPI channel (classical, no deep learning).

Steps: Gaussian smoothing, then an Otsu or local threshold, hole filling, a distance-transform
watershed (in microns) to split touching nuclei, a size filter and the border rule.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import filters, measure, morphology, segmentation

from fociscope2d.params import NucleusParams
from fociscope2d.segment._common import drop_small, edge_labels, odd, relabel, remove_labels

log = logging.getLogger(__name__)


@dataclass
class NucleiResult:
    """Nucleus labels and per-nucleus measurements."""

    labels: np.ndarray
    """(Y, X) int32 nucleus labels (1..n)."""
    table: pd.DataFrame
    """nucleus_id, area_um2, y_um, x_um, touches_edge."""
    n_dropped_edge: int = 0
    notes: list[str] = field(default_factory=list)


def segment_nuclei(dapi: np.ndarray, pixel: tuple[float, float],
                   params: NucleusParams | None = None) -> NucleiResult:
    """Segment nuclei in a (Y, X) DAPI image with pixel size (y, x) in microns."""
    p = params or NucleusParams()
    dapi = np.asarray(dapi, dtype=np.float32)
    if dapi.ndim != 2:
        raise ValueError(f"DAPI image must be (Y, X); got shape {dapi.shape}")
    sm = ndi.gaussian_filter(dapi, [p.smooth_um / v for v in pixel])
    mask = ndi.binary_fill_holes(_threshold(sm, p, pixel))
    labels = _split(mask, pixel, p.split_um, p.split_prominence_um)
    labels = drop_small(labels, p.min_area_um2 / (pixel[0] * pixel[1]))

    dropped = edge_labels(labels) if p.drop_border else set()
    labels = relabel(remove_labels(labels, dropped))
    edge = edge_labels(labels)
    table = _measure(labels, pixel, edge)
    notes = []
    if dropped:
        notes.append(f"{len(dropped)} nuclei touching the image edge dropped")
    if p.drop_border:
        log.info("nuclei: %d found, %d dropped at the edge", len(table), len(dropped))
    else:
        log.info("nuclei: %d found, %d touching the edge", len(table), len(edge))
    return NucleiResult(labels=labels, table=table, n_dropped_edge=len(dropped), notes=notes)


def drawn_nuclei(drawn: np.ndarray, pixel: tuple[float, float]) -> NucleiResult:
    """Nuclei from boundaries drawn by hand: (Y, X) labels, measured like found nuclei."""
    labels = relabel(np.asarray(drawn, dtype=np.int32))
    table = _measure(labels, pixel, edge_labels(labels))
    log.info("nuclei: %d drawn by hand", len(table))
    return NucleiResult(labels=labels, table=table, notes=[f"{len(table)} nuclei drawn by hand; only these are used"])


def _threshold(img: np.ndarray, p: NucleusParams, pixel: tuple[float, float]) -> np.ndarray:
    otsu = filters.threshold_otsu(img)
    if p.threshold == "local":
        local = filters.threshold_local(img, block_size=odd(p.local_block_um / pixel[1]))
        return (img > local) & (img > 0.5 * otsu)
    return img > otsu


def _split(mask: np.ndarray, pixel: tuple[float, ...], split_um: float, prominence_um: float) -> np.ndarray:
    """Distance-transform watershed; peaks closer than ``split_um`` merge into one nucleus."""
    comps = measure.label(mask)
    if comps.max() == 0:
        return comps.astype(np.int32)
    edt = ndi.distance_transform_edt(mask, sampling=pixel)
    smooth = ndi.gaussian_filter(edt, [0.5 * split_um / 4 / v for v in pixel])
    markers = _markers(smooth, mask, pixel, split_um, prominence_um)
    # every component gets at least one marker
    missing = set(range(1, comps.max() + 1)) - set(np.unique(comps[markers > 0]).tolist())
    nxt = int(markers.max()) + 1
    for cid in missing:
        idx = np.argmax(np.where(comps == cid, smooth, -1))
        markers[np.unravel_index(idx, mask.shape)] = nxt
        nxt += 1
    return segmentation.watershed(-smooth, markers, mask=mask).astype(np.int32)


def _markers(img: np.ndarray, mask: np.ndarray, pixel: tuple[float, ...], split_um: float,
             prominence_um: float) -> np.ndarray:
    """Watershed markers from distance-transform maxima.

    A maximum counts only if it stands at least ``prominence_um`` above the saddle to any higher
    maximum (h-maxima), so elongated nuclei with a flat ridge are not cut; maxima closer than
    ``split_um`` to a stronger one are then dropped (greedy, in microns).
    """
    hm = morphology.h_maxima(img, prominence_um) > 0
    hm &= mask
    plateaus, n = ndi.label(hm)
    markers = np.zeros(img.shape, np.int32)
    if n == 0:
        return markers
    pos = np.array(ndi.maximum_position(img, plateaus, index=np.arange(1, n + 1)))
    vals = img[tuple(pos.T)]
    um = pos * np.asarray(pixel)
    tree = cKDTree(um)
    taken = np.zeros(n, bool)
    k = 0
    for i in np.argsort(-vals):
        if taken[i]:
            continue
        k += 1
        markers[tuple(pos[i])] = k
        taken[tree.query_ball_point(um[i], split_um)] = True
    return markers


def _measure(labels: np.ndarray, pixel: tuple[float, float], edge: set[int]) -> pd.DataFrame:
    vy, vx = pixel
    rows = [{"nucleus_id": r.label, "area_um2": r.area * vy * vx, "y_um": r.centroid[0] * vy,
             "x_um": r.centroid[1] * vx, "touches_edge": r.label in edge} for r in measure.regionprops(labels)]
    return pd.DataFrame(rows, columns=["nucleus_id", "area_um2", "y_um", "x_um", "touches_edge"])
