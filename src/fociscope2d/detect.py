"""Foci detection: each focus is one spot with one centre.

Steps (all sizes in microns, converted with the pixel size):

1. Background removal: subtract a wide Gaussian (difference of Gaussians).
2. Laplacian-of-Gaussian filter at the geometric mean of the min and max focus size.
3. Candidates: local maxima of the filtered image above ``candidate_threshold`` noise units.
4. Local contrast test: core mean (radius 1 px) minus a background taken as the second-highest of
   8 ring-sector medians (so an edge of a bright compartment, which brightens half the ring, does not
   pass as a focus), divided by the local noise (MAD of the high-pass residual in the ring, floored by
   the image-wide noise for clipped data).
5. Keep candidates whose SNR passes the threshold of the compartment they sit in, then remove any
   within ``min_distance_um`` of a higher-SNR focus.
6. Measure each focus: sub-pixel centre, half-maximum area, peak and mean intensity.

Detection runs in tiles with an overlap; the candidate threshold uses an image-wide noise estimate,
so the result does not depend on the tile size.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu

from fociscope2d.params import DetectionParams, PerformanceParams

log = logging.getLogger(__name__)

FOCI_COLUMNS = ["focus_id", "y_px", "x_px", "y_um", "x_um", "area_um2", "peak_intensity", "mean_intensity",
                "local_background", "local_snr", "gated"]

COMP_OUTSIDE, COMP_NUCLEUS, COMP_CYTOPLASM = 0, 1, 2
_COMP_NAME = {COMP_OUTSIDE: "outside", COMP_NUCLEUS: "nucleus", COMP_CYTOPLASM: "cytoplasm"}

_HP_SIGMA = 1.0
_k = np.zeros((21, 21))
_k[10, 10] = 1.0
_HP_GAIN = float(np.sqrt(((_k - ndi.gaussian_filter(_k, _HP_SIGMA)) ** 2).sum()))
"""Noise sd of the high-pass residual relative to white-noise sd (calibrates the MAD estimate)."""


@dataclass
class FociResult:
    """Detected foci and detection diagnostics."""

    table: pd.DataFrame
    n_candidates: int
    noise_sd: float
    gate_threshold: float | None = None
    notes: list[str] = field(default_factory=list)


def focus_sigma_px(diameter_um: float, pixel: tuple[float, float]) -> np.ndarray:
    """Gaussian sigma (y, x) in pixels of a focus whose full width at half maximum is ``diameter_um``."""
    s = diameter_um / 2.355
    return np.array([s / pixel[0], s / pixel[1]])


def _robust_sd(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _ring_offsets(r_in: float, r_out: float, nsect: int = 8):
    R = int(np.ceil(r_out))
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(yy, xx)
    ring = (rr >= r_in) & (rr <= r_out)
    ang = np.arctan2(yy, xx)
    sect = (((ang + np.pi) / (2 * np.pi)) * nsect).astype(int) % nsect
    core = rr <= 1.0
    return (yy[ring], xx[ring], sect[ring]), (yy[core], xx[core]), R


def detect_foci(img: np.ndarray, pixel: tuple[float, float], params: DetectionParams | None = None,
                performance: PerformanceParams | None = None,
                compartments: np.ndarray | None = None) -> FociResult:
    """Detect foci in a (Y, X) image.

    Args:
        img: foci channel.
        pixel: (y, x) pixel size in microns.
        params: detection parameters.
        performance: tiling.
        compartments: optional (Y, X) uint8 map (0 outside, 1 nucleus, 2 cytoplasm) used only to pick
            the per-compartment SNR threshold; detection itself always runs over the whole field.
    """
    p = params or DetectionParams()
    perf = performance or PerformanceParams()
    im = np.asarray(img, dtype=np.float32)
    if im.ndim != 2:
        raise ValueError(f"foci image must be (Y, X); got shape {im.shape}")

    # image-wide noise (white-noise sd from the high-pass residual)
    hp = im - ndi.gaussian_filter(im, _HP_SIGMA)
    noise_all = _robust_sd(hp) / _HP_GAIN
    bright = hp[im > np.median(im)]
    noise_floor = (_robust_sd(bright) / _HP_GAIN) if bright.size > 100 else noise_all
    noise_all = max(noise_all, 1e-6)

    s_bg = focus_sigma_px(p.diameter_max_um, pixel) * p.background_scale
    s_log = focus_sigma_px(math.sqrt(p.diameter_min_um * p.diameter_max_um), pixel)
    delta = np.zeros((int(8 * s_log[0]) | 1, int(8 * s_log[1]) | 1), np.float32)
    delta[tuple(n // 2 for n in delta.shape)] = 1
    log_gain = float(np.sqrt((ndi.gaussian_laplace(delta, s_log) ** 2).sum()))
    cand_thr = p.candidate_threshold * noise_all * log_gain

    r_in = p.ring_inner * p.diameter_max_um / pixel[0]
    r_out = p.ring_outer * p.diameter_max_um / pixel[0]
    (ry, rx, rsect), (cy, cx), R = _ring_offsets(r_in, r_out)
    halo = int(np.ceil(4 * max(s_bg[0], s_log[0]))) + R + 2
    tile = max(64, int(perf.tile_px))
    ny, nx = im.shape

    cands: list[np.ndarray] = []
    snrs: list[np.ndarray] = []
    bgs: list[np.ndarray] = []
    for y0 in range(0, ny, tile):
        for x0 in range(0, nx, tile):
            y1, x1 = min(ny, y0 + tile), min(nx, x0 + tile)
            ya, xa = max(0, y0 - halo), max(0, x0 - halo)
            yb, xb = min(ny, y1 + halo), min(nx, x1 + halo)
            c, snr, bg = _tile_candidates(im[ya:yb, xa:xb], s_bg, s_log, cand_thr, (ry, rx, rsect), (cy, cx), R,
                                          noise_floor)
            if c.size == 0:
                continue
            c[:, 0] += ya
            c[:, 1] += xa
            inside = (c[:, 0] >= y0) & (c[:, 0] < y1) & (c[:, 1] >= x0) & (c[:, 1] < x1)
            cands.append(c[inside])
            snrs.append(snr[inside])
            bgs.append(bg[inside])
    if cands:
        cand = np.concatenate(cands)
        snr = np.concatenate(snrs)
        bg = np.concatenate(bgs)
    else:
        cand, snr, bg = np.zeros((0, 2), int), np.zeros(0), np.zeros(0)
    n_cand = len(cand)

    # per-compartment threshold, then distance suppression among the survivors
    if compartments is not None and len(cand):
        codes = compartments[tuple(cand.T)]
        thr = np.array([p.snr_for(_COMP_NAME.get(int(c), "outside")) for c in codes])
    else:
        thr = np.full(len(cand), p.snr_min)
    keep = snr >= thr
    # the background ring must lie inside the image: near the edge a mirrored bright edge row
    # (common camera artefact) looks like a chain of foci, so those candidates are skipped
    near_edge = ((cand[:, 0] < R) | (cand[:, 0] > ny - 1 - R) | (cand[:, 1] < R) | (cand[:, 1] > nx - 1 - R))
    n_edge = int((keep & near_edge).sum())
    keep &= ~near_edge
    cand, snr, bg = cand[keep], snr[keep], bg[keep]
    order = _suppress(cand, snr, pixel, p.min_distance_um)
    cand, snr, bg = cand[order], snr[order], bg[order]

    table = _measure(im, cand, snr, bg, pixel, p)
    gate_thr = None
    notes: list[str] = []
    if n_edge:
        notes.append(f"{n_edge} candidates within {R * pixel[0]:.2g} um of the image edge skipped "
                     "(no full background ring)")
    if p.brightness_gate:
        gate_thr, msg = _gate(table)
        if msg:
            notes.append(msg)
    log.info("foci: %d candidates, %d kept", n_cand, len(table))
    return FociResult(table=table, n_candidates=n_cand, noise_sd=noise_all, gate_threshold=gate_thr, notes=notes)


def _tile_candidates(block, s_bg, s_log, cand_thr, ring, core, R, noise_floor):
    """Candidates and their local SNR within one tile (positions relative to the tile)."""
    bgsub = block - ndi.gaussian_filter(block, s_bg)
    resp = -ndi.gaussian_laplace(bgsub, s_log)
    del bgsub
    is_max = (resp == ndi.maximum_filter(resp, size=3)) & (resp > cand_thr)
    del resp
    pk = np.argwhere(is_max)
    if pk.size == 0:
        return pk, np.zeros(0), np.zeros(0)
    hp = block - ndi.gaussian_filter(block, _HP_SIGMA)
    pim = np.pad(block, R, mode="reflect")
    php = np.pad(hp, R, mode="reflect")
    del hp
    ry, rx, rsect = ring
    cy, cx = core
    nsect = int(rsect.max()) + 1
    snr = np.empty(len(pk))
    bgv = np.empty(len(pk))
    for s in range(0, len(pk), 20000):
        b = pk[s:s + 20000]
        yy = b[:, 0:1] + R
        xx = b[:, 1:2] + R
        ring_v = pim[yy + ry, xx + rx]
        ring_h = php[yy + ry, xx + rx]
        core_v = pim[yy + cy, xx + cx].mean(axis=1)
        meds = np.stack([np.median(ring_v[:, rsect == q], axis=1) for q in range(nsect)], axis=1)
        background = np.sort(meds, axis=1)[:, -2]
        noise = 1.4826 * np.median(np.abs(ring_h), axis=1) / _HP_GAIN
        noise = np.maximum(noise, noise_floor) + 1e-9
        snr[s:s + len(b)] = (core_v - background) / noise
        bgv[s:s + len(b)] = background
    return pk, snr, bgv


def _suppress(cand: np.ndarray, snr: np.ndarray, pixel, min_dist_um: float) -> np.ndarray:
    """Indices of foci kept after greedy suppression (highest SNR first)."""
    if len(cand) == 0:
        return np.zeros(0, int)
    um = cand * np.array(pixel)
    tree = cKDTree(um)
    taken = np.zeros(len(cand), bool)
    keep = []
    for i in np.argsort(-snr, kind="stable"):
        if taken[i]:
            continue
        keep.append(i)
        taken[tree.query_ball_point(um[i], min_dist_um)] = True
    return np.array(keep, int)


def _measure(im, cand, snr, bg, pixel, p: DetectionParams) -> pd.DataFrame:
    rows = []
    rl = max(1, int(np.ceil(p.diameter_max_um / pixel[0])))
    for (y, x), s, b in zip(cand, snr, bg, strict=True):
        # sub-pixel centre from the background-subtracted 3x3 neighbourhood
        sl = (slice(max(0, y - 1), y + 2), slice(max(0, x - 1), x + 2))
        w = np.clip(im[sl] - b, 0, None)
        if w.sum() > 0:
            grid = np.meshgrid(*[np.arange(s_.start, s_.start + n) for s_, n in zip(sl, w.shape, strict=True)],
                               indexing="ij")
            yc, xc = (float((g * w).sum() / w.sum()) for g in grid)
        else:
            yc, xc = float(y), float(x)
        # half-maximum region around the peak
        wsl = (slice(max(0, y - rl), y + rl + 1), slice(max(0, x - rl), x + rl + 1))
        win = im[wsl]
        hm = win >= b + 0.5 * (float(im[y, x]) - b)
        lab, _ = ndi.label(hm)
        centre = lab[y - wsl[0].start, x - wsl[1].start]
        region = lab == centre if centre > 0 else np.zeros_like(hm)
        npix = int(region.sum())
        rows.append({
            "y_px": yc, "x_px": xc, "y_um": yc * pixel[0], "x_um": xc * pixel[1],
            "area_um2": npix * pixel[0] * pixel[1], "peak_intensity": float(im[sl].max()),
            "mean_intensity": float(win[region].mean()) if npix else float(im[y, x]),
            "local_background": float(b), "local_snr": float(s), "gated": False})
    df = pd.DataFrame(rows, columns=FOCI_COLUMNS[1:])
    df = df.sort_values(["y_px", "x_px"], kind="stable").reset_index(drop=True)
    df.insert(0, "focus_id", np.arange(1, len(df) + 1))
    return df


def _gate(table: pd.DataFrame) -> tuple[float | None, str]:
    """Mark the dim population (Otsu split of log peak-above-background) as gated."""
    if len(table) < 10:
        return None, "brightness gate skipped: fewer than 10 foci"
    amp = np.log10(np.clip(table.peak_intensity - table.local_background, 1e-3, None)).to_numpy()
    nbins = 256
    # threshold_otsu returns a bin centre; the lower class includes that whole bin, so use its upper edge
    edge = float(threshold_otsu(amp, nbins=nbins)) + (amp.max() - amp.min()) / (2 * nbins)
    low, high = amp[amp <= edge], amp[amp > edge]
    t = (low.max() + high.min()) / 2 if len(low) and len(high) else edge
    table["gated"] = amp < t
    return 10 ** t, f"brightness gate: {int(table.gated.sum())} dim detections gated (threshold {10 ** t:.4g})"
