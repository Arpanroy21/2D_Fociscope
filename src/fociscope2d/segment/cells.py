"""Cell segmentation from a phase-contrast (or brightfield) channel, seeded by nuclei.

Steps: segment cells (classical by default, Cellpose as an optional
extra), then match cells to nuclei and flag what needs a human look.

Classical method: positive phase contrast shows cells darker than the background, with textured
interiors and a bright halo just outside. Foreground = (dark or textured) and not halo-bright, cleaned
with small openings/closings and hole filling, plus every nucleus footprint. A watershed on a bright
ridge map (cell-cell borders are bright lines) seeded by the nuclei divides the foreground. Because
each nucleus seeds its own region, the classical method gives exactly one nucleus per cell: it cannot
recognise multinucleated cells, and a log note says so. Cellpose finds cells without the nuclei, so
cells holding several nuclei can be flagged (or split) there.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import filters, morphology, segmentation

from fociscope2d.errors import ParameterError
from fociscope2d.params import CellParams
from fociscope2d.segment._common import edge_labels, relabel

log = logging.getLogger(__name__)

# classical foreground (in units of the background's own noise / texture)
_TEXTURE_RATIO = 2.5     # local texture above this multiple of the background texture is cell
_DARK_SD = 2.0           # smoothed intensity this many noise sd below the background is cell
_BRIGHT_SD = 3.0         # this many sd above the background is halo, never cell
_BG_SCALE_UM = 8.0       # scale of the background (illumination) estimate
_NUC_IN_CELL = 0.5       # a nucleus belongs to the cell covering at least this fraction of it
_HUGS_NUCLEUS = 1.5      # median cell / nucleus area below this means outlines follow the nuclei
_TIGHT_CELL = 1.2         # a cell below this multiple of its nuclei's area gets named in a warning
_NO_NUCLEUS_FRACTION = 0.25
_NO_CELL_FRACTION = 0.10

CELL_COLUMNS = ["cell_id", "area_um2", "n_nuclei", "nucleus_ids", "multinucleated", "touches_edge",
                "area_outlier", "y_um", "x_um"]
NUCLEUS_CELL_COLUMNS = ["nucleus_id", "cell_id", "no_cell"]


@dataclass
class CellsResult:
    """Cell labels, cell-nucleus matching and QC flags."""

    labels: np.ndarray
    """(Y, X) int32 cell labels (1..n). Edge cells are kept and flagged; cells without a nucleus are removed."""
    table: pd.DataFrame
    """One row per cell: see :data:`CELL_COLUMNS`. ``nucleus_ids`` is ``;``-separated."""
    nucleus_cell: pd.DataFrame
    """One row per nucleus: nucleus_id, cell_id (0 when none), no_cell."""
    method: str
    n_no_nucleus: int = 0
    """Cells without a nucleus (dropped)."""
    n_small: int = 0
    """Cells below ``min_area_um2`` (dropped)."""
    warnings: list[str] = field(default_factory=list)
    """Signs that the cell outlines are unreliable; also logged at WARNING level."""
    notes: list[str] = field(default_factory=list)


def segment_cells(phase: np.ndarray, nuclei: np.ndarray, pixel_um: float,
                  params: CellParams | None = None, dapi: np.ndarray | None = None) -> CellsResult:
    """Segment cells in a phase image and match them to nuclei.

    Args:
        phase: (Y, X) phase or brightfield image.
        nuclei: (Y, X) nucleus labels, including nuclei at the image edge (the seeds must be
            complete, otherwise a neighbour grows into an edge cell). Border rules are applied later.
        pixel_um: pixel size.
        params: cell parameters.
        dapi: optional (Y, X) DAPI image; Cellpose uses it as a second channel (classical ignores it).
    """
    p = params or CellParams()
    plane = np.asarray(phase, dtype=np.float32)
    nuc = np.asarray(nuclei, dtype=np.int32)
    if plane.shape != nuc.shape:
        raise ValueError(f"phase image {plane.shape} and nucleus labels {nuc.shape} differ in size")
    notes: list[str] = []

    if p.method == "classical":
        raw = _classical(plane, nuc, pixel_um, p)
        notes.append("classical cell segmentation gives one nucleus per cell, so multinucleated cells are not "
                     "detected (use cell method cellpose for that)")
    elif p.method == "cellpose":
        from fociscope2d.segment.cellpose_backend import cellpose_cells

        raw = cellpose_cells(plane, nuc, pixel_um, p, dapi)
    else:
        raise ParameterError(f"unknown cell method {p.method!r}: choose classical or cellpose")

    labels, n_small = _drop_small(raw, p.min_area_um2 / pixel_um ** 2)
    labels, table, nucleus_cell, n_no_nuc = _match(labels, nuc, pixel_um, p)
    warns = _warnings(table, nucleus_cell, nuc, labels, pixel_um, p, n_no_nuc)
    if p.method == "classical":
        warns.insert(0, "cells were segmented with the classical method, which is unreliable on many real phase "
                        "images; check phase_cells.png (the Cellpose option is more robust)")
    for w in warns:
        log.warning("cells: %s", w)
    if n_no_nuc:
        notes.append(f"{n_no_nuc} cells without a nucleus ignored")
    if n_small:
        notes.append(f"{n_small} cells smaller than {p.min_area_um2:g} um2 dropped")
    log.info("cells: %d (%s), %d multinucleated, %d nuclei without a cell", len(table), p.method,
             int(table.multinucleated.sum()), int(nucleus_cell.no_cell.sum()))
    return CellsResult(labels=labels, table=table, nucleus_cell=nucleus_cell, method=p.method,
                       n_no_nucleus=n_no_nuc, n_small=n_small, warnings=warns, notes=notes)


def drawn_cells(drawn: np.ndarray, nuclei: np.ndarray, pixel_um: float,
                params: CellParams | None = None) -> CellsResult:
    """Cells from boundaries drawn by hand: (Y, X) labels, matched to nuclei the same way as found cells."""
    p = params or CellParams()
    nuc = np.asarray(nuclei, dtype=np.int32)
    labels, table, nucleus_cell, n_no_nuc = _match(np.asarray(drawn, np.int32), nuc, pixel_um, p)
    notes = [f"{len(table)} cells drawn by hand; only these are counted"]
    warns = []
    if n_no_nuc:
        warns.append(f"{n_no_nuc} drawn cells hold no detected nucleus and were left out")
    for w in warns:
        log.warning("cells: %s", w)
    log.info("cells: %d drawn by hand", len(table))
    return CellsResult(labels=labels, table=table, nucleus_cell=nucleus_cell, method="manual",
                       n_no_nucleus=n_no_nuc, warnings=warns, notes=notes)


def _classical(plane: np.ndarray, nuc: np.ndarray, px: float, p: CellParams) -> np.ndarray:
    fg, pn = _foreground(plane, nuc, px, p.smooth_um)
    ridge = filters.sato(pn, sigmas=[0.2 / px, 0.4 / px], black_ridges=False)
    # foreground pieces without a nucleus get their own seed, so they are counted (and then dropped)
    seeds = nuc.copy()
    comp, n = ndi.label(fg)
    if n:
        seeded = np.zeros(n + 1, bool)
        seeded[np.unique(comp[nuc > 0])] = True
        free = np.flatnonzero(~seeded[1:]) + 1
        new = np.zeros(n + 1, np.int32)
        new[free] = np.arange(1, free.size + 1) + int(nuc.max())
        seeds = np.where((seeds == 0) & (new[comp] > 0), new[comp], seeds)
    return segmentation.watershed(ridge, seeds, mask=fg).astype(np.int32)


def _foreground(plane: np.ndarray, nuc: np.ndarray, px: float, smooth_um: float) -> tuple[np.ndarray, np.ndarray]:
    """Cell foreground and the background-subtracted phase plane."""
    img = plane.astype(np.float64)
    s = max(smooth_um / px, 1.0)
    fine = ndi.gaussian_filter(img, max(0.15 / px, 0.5))
    mu = ndi.gaussian_filter(fine, s)
    tex = np.sqrt(np.clip(ndi.gaussian_filter(fine * fine, s) - mu * mu, 0, None))
    rough = tex > filters.threshold_otsu(tex)
    bg_mask = ~ndi.binary_dilation(rough | (nuc > 0), iterations=max(1, int(round(1.0 / px))))
    if bg_mask.sum() < 100:  # confluent field: fall back to the whole image
        bg_mask = np.ones_like(bg_mask)
    w = bg_mask.astype(np.float64)
    big = _BG_SCALE_UM / px
    bg = ndi.gaussian_filter(img * w, big) / (ndi.gaussian_filter(w, big) + 1e-9)
    pn = fine - bg
    resid = pn[bg_mask]
    noise = 1.4826 * float(np.median(np.abs(resid - np.median(resid)))) + 1e-9
    tex_bg = float(np.median(tex[bg_mask])) + 1e-9

    bright = ndi.gaussian_filter(pn, 0.2 / px) > _BRIGHT_SD * noise
    fg = ((tex / tex_bg > _TEXTURE_RATIO) | (ndi.gaussian_filter(pn, s) < -_DARK_SD * noise)) & ~bright
    fg = ndi.binary_opening(fg, morphology.disk(max(1, int(0.4 / px))))
    fg = ndi.binary_closing(fg, morphology.disk(max(1, int(0.5 / px))), border_value=0)
    fg = ndi.binary_fill_holes(fg) | (nuc > 0)
    fg = ndi.binary_opening(fg, morphology.disk(max(1, int(0.75 / px)))) | (nuc > 0)
    return fg, pn


def _drop_small(labels: np.ndarray, min_px: float) -> tuple[np.ndarray, int]:
    counts = np.bincount(labels.ravel())
    small = np.flatnonzero(counts < min_px)
    small = small[(small > 0) & (counts[small] > 0)]
    if small.size:
        labels = labels.copy()
        labels[np.isin(labels, small)] = 0
    return labels, int(small.size)


def _match(labels: np.ndarray, nuc: np.ndarray, px: float, p: CellParams
           ) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, int]:
    """Assign nuclei to cells, drop cells without a nucleus, flag or split multinucleated cells."""
    nuc_ids = np.unique(nuc)
    nuc_ids = nuc_ids[nuc_ids > 0]

    def owner(lab: np.ndarray) -> dict[int, int]:
        out = {}
        for n in nuc_ids:
            under = lab[nuc == n]
            c = np.bincount(under, minlength=1)
            c[0] = 0
            best = int(c.argmax())
            out[int(n)] = best if best and c[best] >= _NUC_IN_CELL * under.size else 0
        return out

    own = owner(labels)
    held: dict[int, list[int]] = {}
    for n, c in own.items():
        if c:
            held.setdefault(c, []).append(n)
    cell_ids = np.unique(labels)
    cell_ids = cell_ids[cell_ids > 0]
    no_nuc = [int(c) for c in cell_ids if int(c) not in held]
    if no_nuc:
        labels = labels.copy()
        labels[np.isin(labels, no_nuc)] = 0

    if p.multinucleated == "split" and any(len(v) > 1 for v in held.values()):
        labels = labels.copy()
        nxt = int(labels.max()) + 1
        for c, ns in held.items():
            if len(ns) < 2:
                continue
            mask = labels == c
            seeds = np.zeros(labels.shape, np.int32)
            for n in ns:
                seeds[(nuc == n) & mask] = nxt
                nxt += 1
            dist = ndi.distance_transform_edt(seeds == 0)
            labels[mask] = segmentation.watershed(dist, seeds, mask=mask)[mask]
    elif p.multinucleated not in ("flag", "split"):
        raise ParameterError(f"unknown multinucleated option {p.multinucleated!r}: choose flag or split")

    labels = relabel(labels)
    own = owner(labels)
    held = {}
    for n, c in own.items():
        if c:
            held.setdefault(c, []).append(n)

    edge = edge_labels(labels)
    ids = np.arange(1, int(labels.max()) + 1)
    area = np.bincount(labels.ravel(), minlength=len(ids) + 1)[1:] * px * px
    cy = ndi.mean(np.indices(labels.shape)[0], labels, ids) if len(ids) else np.zeros(0)
    cx = ndi.mean(np.indices(labels.shape)[1], labels, ids) if len(ids) else np.zeros(0)
    med = float(np.median(area)) if len(area) else 0.0
    r = p.area_warn_ratio
    table = pd.DataFrame({
        "cell_id": ids,
        "area_um2": area,
        "n_nuclei": [len(held.get(int(i), [])) for i in ids],
        "nucleus_ids": [";".join(str(n) for n in sorted(held.get(int(i), []))) for i in ids],
        "multinucleated": [len(held.get(int(i), [])) > 1 for i in ids],
        "touches_edge": [int(i) in edge for i in ids],
        "area_outlier": (area < med / r) | (area > med * r) if len(ids) else np.zeros(0, bool),
        "y_um": np.asarray(cy) * px,
        "x_um": np.asarray(cx) * px,
    }, columns=CELL_COLUMNS)
    nucleus_cell = pd.DataFrame({"nucleus_id": nuc_ids.astype(int),
                                 "cell_id": [own[int(n)] for n in nuc_ids],
                                 "no_cell": [own[int(n)] == 0 for n in nuc_ids]}, columns=NUCLEUS_CELL_COLUMNS)
    return labels, table, nucleus_cell, len(no_nuc)


def _warnings(table: pd.DataFrame, nucleus_cell: pd.DataFrame, nuc: np.ndarray, labels: np.ndarray,
              px: float, p: CellParams, n_no_nuc: int) -> list[str]:
    out = []
    n = len(table)
    if n == 0:
        return ["no cells found in the phase channel"]
    k = int(table.area_outlier.sum())
    if k:
        out.append(f"{k} of {n} cells are much smaller or larger than the median cell "
                   f"(ratio {p.area_warn_ratio:g}); their outlines may be wrong")
    nuc_area = np.bincount(nuc.ravel())[1:]
    nuc_area = nuc_area[nuc_area > 0] * px * px
    if len(nuc_area) and float(np.median(table.area_um2)) < _HUGS_NUCLEUS * float(np.median(nuc_area)):
        out.append(f"the median cell is only {np.median(table.area_um2) / np.median(nuc_area):.2g} x the median "
                   "nucleus area: cell outlines probably follow the nuclei, so cytoplasm counts are not reliable")
    nuc_px = np.bincount(nuc.ravel())
    tight = [int(c) for c, ids in zip(table.cell_id, table.nucleus_ids, strict=True) if ids and
             np.bincount(labels.ravel(), minlength=int(c) + 1)[int(c)]
             < _TIGHT_CELL * sum(nuc_px[int(i)] for i in ids.split(";"))]
    if tight:
        shown = ", ".join(map(str, tight[:10])) + (" ..." if len(tight) > 10 else "")
        out.append(f"{len(tight)} cells are barely larger than their nucleus (cell ids {shown}); "
                   "their cytoplasm was probably missed")
    if n_no_nuc > _NO_NUCLEUS_FRACTION * (n + n_no_nuc):
        out.append(f"{n_no_nuc} cell-like regions had no nucleus (debris or a poor phase segmentation)")
    k = int(nucleus_cell.no_cell.sum())
    if k > _NO_CELL_FRACTION * max(len(nucleus_cell), 1):
        out.append(f"{k} of {len(nucleus_cell)} nuclei have no cell around them")
    frac = float((labels > 0).mean())
    if frac > 0.9:
        out.append(f"cells cover {frac:.0%} of the field; in a confluent field the cell borders are guesses")
    return out
