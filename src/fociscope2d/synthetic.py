"""Synthetic images with known foci, nuclei and cells, for tests, benchmarks and demos.

The field is 50 x 50 um with five cells: four isolated and one touching pair (touching nuclei and
touching cells). Foci are Gaussian spots of varied size and brightness, placed in known
compartments:

* ``nucleus``: inside the (eroded) nucleus;
* ``cytoplasm``: inside the cell, clear of the nucleus;
* ``outside``: well away from every cell.

The foci channel has compartment-dependent background, uneven illumination, Poisson shot noise and
Gaussian read noise. A phase-contrast-like image (dark textured cells with bright halos, debris) has
known cell boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

FIELD_UM = 50.0
# nucleus layout: (centre y, centre x, radius along u, radius along v, angle); um
# nuclei 4 and 5 touch (flat contact ~2 um wide, centres 6.8 um apart)
_NUCLEI = [(12.0, 12.0, 4.5, 3.6, 0.3), (13.0, 37.0, 4.0, 3.5, 1.2), (37.0, 12.0, 4.6, 3.4, 2.0),
           (35.5, 33.0, 4.2, 3.3, 0.8), (39.5, 38.5, 3.6, 3.0, 0.2)]
_CELL_RADIUS = [9.5, 9.0, 9.8, 7.5, 6.5]
TOUCHING_NUCLEI = (4, 5)
"""Label ids of the nucleus pair that touch (their cells touch too)."""
NO_NUCLEUS_CELL_ID = 99


@dataclass
class SyntheticData:
    """A synthetic multichannel image and its ground truth."""

    image: np.ndarray
    """(C, Y, X) float32; channels as in :attr:`channel_names`."""
    channel_names: list[str]
    pixel_um: tuple[float, float]
    nuclei: np.ndarray
    """(Y, X) int32 ground-truth nucleus labels (1..5)."""
    cells: np.ndarray
    """(Y, X) int32 ground-truth cell labels; cell i holds nucleus i (99: cell without nucleus)."""
    foci: pd.DataFrame
    """One row per focus: focus_id, y_um, x_um, compartment, cell_id, amplitude, sigma_um."""
    settings: dict = field(default_factory=dict)

    @property
    def dapi(self) -> np.ndarray:
        return self.image[self.channel_names.index("DAPI")]

    @property
    def foci_image(self) -> np.ndarray:
        return self.image[self.channel_names.index("FOCI")]

    @property
    def phase(self) -> np.ndarray | None:
        return self.image[self.channel_names.index("PHASE")] if "PHASE" in self.channel_names else None

    def counts(self) -> pd.DataFrame:
        """Ground-truth foci per cell and compartment (cells 1..5)."""
        f = self.foci[self.foci.cell_id > 0]
        t = f.pivot_table(index="cell_id", columns="compartment", values="focus_id", aggfunc="count",
                          fill_value=0)
        t = t.reindex(columns=["nucleus", "cytoplasm"], fill_value=0)
        t["cell"] = t["nucleus"] + t["cytoplasm"]
        return t.reindex(range(1, len(_NUCLEI) + 1), fill_value=0)

    def save_tiff(self, path: str | Path) -> Path:
        """Write an OME-TIFF (uint16, axes CYX) with channel names and pixel size."""
        import tifffile

        path = Path(path)
        data = np.clip(np.round(self.image), 0, 65535).astype(np.uint16)
        y, x = self.pixel_um
        tifffile.imwrite(path, data, ome=True, photometric="minisblack", metadata={
            "axes": "CYX", "PhysicalSizeY": y, "PhysicalSizeX": x,
            "Channel": {"Name": list(self.channel_names)}})
        return path


def make_synthetic(
    seed: int = 0,
    *,
    snr: float = 8.0,
    pixel_um: tuple[float, float] = (0.13, 0.13),
    nuc_bg: float = 3.0,
    cyto_bg: float = 1.5,
    out_bg: float = 1.0,
    foci_per_nucleus: tuple[int, int] = (6, 16),
    foci_per_cytoplasm: tuple[int, int] = (4, 11),
    foci_outside: int = 6,
    focus_sigma_um: tuple[float, float] = (0.12, 0.2),
    focus_scale: float = 1.0,
    min_sep_um: float = 0.6,
    with_phase: bool = True,
    hard_phase: bool = False,
    no_nucleus_cell: bool = False,
    multinucleated_cell: bool = False,
) -> SyntheticData:
    """Generate a synthetic image.

    Args:
        snr: median focus amplitude over noise sd at the nuclear background (before illumination,
            which lowers it in parts of the field).
        pixel_um: (y, x) pixel size.
        nuc_bg, cyto_bg, out_bg: background levels of the foci channel per compartment (relative).
        focus_sigma_um: range of the spot sigma.
        focus_scale: multiplies every focus amplitude (0 gives an image with no foci).
        min_sep_um: minimum distance between foci.
        with_phase: add a phase-like channel.
        hard_phase: weaker halos and cell-cell borders, more debris and noise.
        no_nucleus_cell: add a small cell without a nucleus (id 99).
        multinucleated_cell: merge the touching pair into one cell (id 4) holding nuclei 4 and 5.
    """
    rng = np.random.default_rng(seed)
    vy, vx = (float(v) for v in pixel_um)
    ny, nx = int(round(FIELD_UM / vy)), int(round(FIELD_UM / vx))
    y1 = (np.arange(ny) * vy)[:, None]
    x1 = (np.arange(nx) * vx)[None, :]

    nuclei = np.zeros((ny, nx), np.int32)
    for i, (cy, cx, ru, rv, a) in enumerate(_NUCLEI, 1):
        dy, dx = y1 - cy, x1 - cx
        u = dy * np.cos(a) + dx * np.sin(a)
        v = -dy * np.sin(a) + dx * np.cos(a)
        nuclei[((u / ru) ** 2 + (v / rv) ** 2 <= 1) & (nuclei == 0)] = i
    nuc_any = nuclei > 0

    cells = _cells_2d(ny, nx, vy, vx, rng, nuclei)
    if multinucleated_cell:
        cells[cells == TOUCHING_NUCLEI[1]] = TOUCHING_NUCLEI[0]
    if no_nucleus_cell:
        yy, xx = np.ogrid[:ny, :nx]
        cells[(np.hypot(yy * vy - 24.0, xx * vx - 46.0) < 3.5) & (cells == 0)] = NO_NUCLEUS_CELL_ID

    # ----- foci positions
    rows: list[dict] = []

    def place(mask: np.ndarray, n: int, comp: str) -> None:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        placed = tries = 0
        while placed < n and tries < 20000:
            tries += 1
            y, x = np.unravel_index(idx[rng.integers(idx.size)], mask.shape)
            p = np.array([y * vy, x * vx]) + rng.uniform(-0.5, 0.5, 2) * [vy, vx]
            if rows and np.min(np.linalg.norm(np.array([r["pos"] for r in rows]) - p, axis=1)) < min_sep_um:
                continue
            rows.append({"pos": p, "compartment": comp, "cell_id": int(cells[y, x]) if comp != "outside" else 0})
            placed += 1

    um = max(1, int(round(0.4 / vy)))
    nuc_core = ndi.binary_erosion(nuc_any, iterations=um)
    near_nuc = ndi.binary_dilation(nuc_any, iterations=max(1, int(round(0.6 / vy))))
    cell_core = ndi.binary_erosion(cells > 0, iterations=um)
    cyto = (cells > 0) & (cells < NO_NUCLEUS_CELL_ID) & ~near_nuc & cell_core
    far = ndi.distance_transform_edt(cells == 0, sampling=(vy, vx)) > 1.5
    border = int(round(1.5 / vy))
    far[:border] = far[-border:] = False
    far[:, :border] = far[:, -border:] = False
    for i in range(1, len(_NUCLEI) + 1):
        place(nuc_core & (nuclei == i), int(rng.integers(*foci_per_nucleus)), "nucleus")
        place(cyto & (cells == i), int(rng.integers(*foci_per_cytoplasm)), "cytoplasm")
    place(far, foci_outside, "outside")

    # ----- foci channel
    sigma = rng.uniform(*focus_sigma_um, len(rows))
    amp = focus_scale * np.exp(rng.normal(0.0, 0.45, len(rows)))
    smooth = (0.5 / vy, 0.5 / vx)
    nuc_s = ndi.gaussian_filter(nuc_any.astype(np.float32), smooth)
    cell_s = ndi.gaussian_filter((cells > 0).astype(np.float32), smooth)
    bg = out_bg + (cyto_bg - out_bg) * cell_s + (nuc_bg - cyto_bg) * nuc_s
    signal = np.zeros((ny, nx), np.float32)
    for r, s, a in zip(rows, sigma, amp, strict=True):
        _add_gaussian(signal, r["pos"], s, a, (vy, vx))
    illum = (0.75 + 0.5 * (x1 / FIELD_UM) * (0.8 + 0.4 * y1 / FIELD_UM)).astype(np.float32)
    read = 2.0
    photons = (snr ** 2 * nuc_bg + np.sqrt(snr ** 4 * nuc_bg ** 2 + 4 * snr ** 2 * read ** 2)) / 2
    clean = (bg + signal) * illum * photons
    foci_img = rng.poisson(clean).astype(np.float32) + rng.normal(0, read, clean.shape).astype(np.float32) + 100

    # ----- DAPI channel
    tex = ndi.gaussian_filter(rng.normal(0, 1, (ny, nx)).astype(np.float32), 2)
    tex /= tex.std() + 1e-9
    dapi_clean = (nuc_any * np.clip(1 + 0.25 * tex, 0.2, None) + 0.05) * illum
    dapi_clean = ndi.gaussian_filter(dapi_clean, (0.15 / vy, 0.15 / vx)) * 400
    dapi = rng.poisson(np.clip(dapi_clean, 0, None)).astype(np.float32) + rng.normal(0, 3, dapi_clean.shape) + 100

    channels = [dapi.astype(np.float32), foci_img]
    names = ["DAPI", "FOCI"]
    if with_phase:
        channels.append((phase_like(cells, nuc_any, vy, rng, hard_phase) * 10000).astype(np.float32))
        names.append("PHASE")

    pos = np.array([r["pos"] for r in rows]).reshape(-1, 2)
    foci = pd.DataFrame({
        "focus_id": np.arange(1, len(rows) + 1), "y_um": pos[:, 0], "x_um": pos[:, 1],
        "compartment": [r["compartment"] for r in rows], "cell_id": [r["cell_id"] for r in rows],
        "amplitude": amp, "sigma_um": sigma})
    settings = {k: v for k, v in locals().items() if k in (
        "seed", "snr", "pixel_um", "nuc_bg", "cyto_bg", "out_bg", "focus_scale", "with_phase", "hard_phase",
        "no_nucleus_cell", "multinucleated_cell")}
    return SyntheticData(np.stack(channels).astype(np.float32), names, (vy, vx), nuclei, cells, foci, settings)


def _cells_2d(ny: int, nx: int, vy: float, vx: float, rng: np.random.Generator,
              nuclei: np.ndarray) -> np.ndarray:
    yy = (np.arange(ny) * vy)[:, None]
    xx = (np.arange(nx) * vx)[None, :]
    cents = np.array([(c[0], c[1]) for c in _NUCLEI])
    d = np.stack([np.hypot(yy - cy, xx - cx) for cy, cx in cents])
    ang = np.stack([np.arctan2(yy - cy, xx - cx) for cy, cx in cents])
    phase = rng.uniform(0, 6, (len(_NUCLEI), 1, 1))
    rad = np.array(_CELL_RADIUS)[:, None, None] * (1 + 0.12 * np.sin(3 * ang + phase) + 0.06 * np.sin(5 * ang))
    vor = d.argmin(0)
    inside = np.take_along_axis(d <= rad, vor[None], 0)[0]
    cells = np.where(inside, vor + 1, 0).astype(np.int32)
    return np.where(nuclei > 0, nuclei, cells).astype(np.int32)


def _add_gaussian(img: np.ndarray, pos_um: np.ndarray, sigma_um: float, amp: float,
                  pixel: tuple[float, float]) -> None:
    sl = []
    grids = []
    for k in range(2):
        c = pos_um[k] / pixel[k]
        r = 4 * sigma_um / pixel[k] + 1
        lo, hi = max(0, int(c - r)), min(img.shape[k], int(c + r) + 2)
        sl.append(slice(lo, hi))
        grids.append(np.exp(-((np.arange(lo, hi) * pixel[k] - pos_um[k]) ** 2) / (2 * sigma_um ** 2)))
    img[tuple(sl)] += (amp * grids[0][:, None] * grids[1][None, :]).astype(img.dtype)


def phase_like(cells: np.ndarray, nuc2d: np.ndarray, px_um: float, rng: np.random.Generator,
               hard: bool = False) -> np.ndarray:
    """A phase-contrast-like 2D image: textured dark cells, bright halos, faint cell-cell lines, debris."""
    ny, nx = cells.shape
    fg = cells > 0
    s = 0.13 / px_um
    gran = ndi.gaussian_filter(rng.normal(0, 1, (ny, nx)), 1.2 * s)
    gran /= gran.std() + 1e-9
    tex = 0.05 if hard else 0.10
    img = np.ones((ny, nx))
    img = np.where(fg, 0.85 + tex * gran, img)
    img = np.where(nuc2d, 0.88 + 0.3 * tex * gran, img)
    d_out = ndi.distance_transform_edt(~fg) / s
    d_in = ndi.distance_transform_edt(fg) / s
    img += (0.12 if hard else 0.35) * np.exp(-d_out / 2.0) * (~fg) - 0.1 * np.exp(-d_in / 2.0) * fg
    cc = find_boundaries(cells, mode="inner") & ndi.binary_erosion(fg, iterations=max(1, int(2 * s)))
    line = ndi.gaussian_filter(cc.astype(float), 0.8 * s)
    if line.max() > 0:
        img += (0.03 if hard else 0.12) * line / line.max()
    yy, xx = np.ogrid[:ny, :nx]
    for _ in range(12 if hard else 6):
        y, x = rng.integers(0, ny), rng.integers(0, nx)
        img += 0.4 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * (1.5 * s) ** 2))
    img *= 0.85 + 0.3 * xx / nx
    img += rng.normal(0, 0.03 if hard else 0.015, img.shape)
    return img.astype(np.float32)
