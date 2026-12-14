"""Verification figures: overlays, phase panel, brightness QC.

Colours follow the Okabe-Ito colour-blind-safe palette, and each compartment also has its own marker
shape, so nothing depends on colour alone. Matplotlib is used through its object API (no pyplot), so
figures render without a display.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from skimage.segmentation import find_boundaries

if TYPE_CHECKING:
    from fociscope2d.pipeline import ImageResult

log = logging.getLogger(__name__)

SKY_BLUE = "#56B4E9"      # nucleus outlines
YELLOW = "#F0E442"        # cell outlines
ORANGE = "#E69F00"        # nucleus foci (circles)
GREEN = "#009E73"         # cytoplasm foci (squares)
VERMILLION = "#D55E00"    # outside or not counted (crosses)
GREY = "#999999"          # excluded (edge) objects
MARKERS = {"nucleus": ("o", ORANGE), "cytoplasm": ("s", GREEN), "excluded": ("x", VERMILLION)}
HALO = [patheffects.withStroke(linewidth=2.5, foreground="black")]
MIN_SIDE_PX = 1000  # small images are upscaled so labels stay readable


def write_figures(res: ImageResult, folder: Path) -> list[Path]:
    """Write every figure chosen in ``res.params.output`` for one image; return the paths."""
    out: list[Path] = []
    if res.data is None:
        log.warning("%s: no image data kept, figures skipped", res.image)
        return out
    if res.has_phase and res.cells_result is not None:
        out.append(phase_panel(res, folder / "phase_cells.png"))
    for ch, idx in res.channels.items():
        foci = res.foci[res.foci.channel == ch]
        out.append(overlay(res, ch, res.data.channel(idx), foci, folder / f"overlay_{ch}.png"))
        out.append(brightness(res, ch, foci, folder / f"brightness_{ch}.png"))
    return out


# ---------------------------------------------------------------------------------------------- helpers
def _scale(shape: tuple[int, int]) -> float:
    return max(1.0, MIN_SIDE_PX / max(shape))


def _canvas(shape: tuple[int, int], header: list[str]) -> tuple[Figure, object, float]:
    """A figure showing the image at (at least) one output pixel per image pixel, with a header band on top.

    The header sits above the image so it never hides cells at the top edge.
    """
    ny, nx = shape
    s = _scale(shape)
    dpi = 100
    w, h = nx * s / dpi, ny * s / dpi
    fs = _font(shape)
    chars = max(30, int(w * dpi / (fs * dpi / 72 * 0.55)))
    lines = _wrap(header, chars)
    band = (len(lines) * fs * 1.45 + 10) / 72
    fig = Figure(figsize=(w, h + band), dpi=dpi, facecolor="black")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, h / (h + band)))
    ax.set_axis_off()
    fig.text(0.005, 1 - 4 / 72 / (h + band), "\n".join(lines), color="white", fontsize=fs, va="top", ha="left")
    return fig, ax, s


def _font(shape: tuple[int, int]) -> float:
    """Font size that scales with the output image height (about 11 pt at 1000 px)."""
    return max(8.0, 11.0 * shape[0] * _scale(shape) / 1000)


def _line_px(shape: tuple[int, int]) -> int:
    """Outline thickness in image pixels: 1, plus 1 per 1000 px of image size."""
    return max(1, int(round(max(shape) / 1000)))


def _grey(img: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.8) -> np.ndarray:
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    return np.clip((img - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)


def _outline_rgba(labels: np.ndarray, colour: str, alpha: float = 1.0) -> np.ndarray:
    from matplotlib.colors import to_rgba
    from scipy import ndimage as ndi

    edge = find_boundaries(labels, mode="inner")
    if _line_px(labels.shape) > 1:
        edge = ndi.binary_dilation(edge, iterations=_line_px(labels.shape) - 1)
    rgba = np.zeros((*labels.shape, 4), np.float32)
    rgba[edge] = to_rgba(colour, alpha)
    return rgba


def _excluded_labels(res: ImageResult) -> tuple[set[int], set[int]]:
    from fociscope2d.assign import excluded_objects

    if res.nuclei is None:
        return set(), set()
    return excluded_objects(res.nuclei, res.cells_result, res.params)


def _grey_means(res: ImageResult) -> str:
    drawn = res.cells_result is not None and res.cells_result.method == "manual"
    return "outside the drawn cells" if drawn else "excluded at the edge"


def _draw_outlines(ax, res: ImageResult) -> None:
    nuc_drop, cell_drop = _excluded_labels(res)
    foot = res.nuclei_labels
    if res.cell_labels is not None:
        keep = np.where(np.isin(res.cell_labels, list(cell_drop)), 0, res.cell_labels)
        ax.imshow(_outline_rgba(keep, YELLOW), interpolation="nearest", zorder=3)
        if cell_drop:
            gone = np.where(np.isin(res.cell_labels, list(cell_drop)), res.cell_labels, 0)
            ax.imshow(_outline_rgba(gone, GREY, 0.8), interpolation="nearest", zorder=3)
    keep = np.where(np.isin(foot, list(nuc_drop)), 0, foot)
    ax.imshow(_outline_rgba(keep, SKY_BLUE), interpolation="nearest", zorder=3)
    if nuc_drop:
        ax.imshow(_outline_rgba(np.where(np.isin(foot, list(nuc_drop)), foot, 0), GREY, 0.8),
                  interpolation="nearest", zorder=3)


def _label_ids(ax, res: ImageResult, fontsize: float) -> None:
    """Cell IDs at cell centres (nucleus IDs without phase), white with a dark halo."""
    if res.cell_labels is not None and res.cells_result is not None:
        t = res.cells_result.table
        px = res.info["pixel_um"][1]
        for cid, y, x in zip(t.cell_id, t.y_um / px, t.x_um / px, strict=True):
            ax.text(x, y, str(int(cid)), color="white", fontsize=fontsize, ha="center", va="center",
                    path_effects=HALO, zorder=4)
    elif res.nuclei is not None:
        t = res.nuclei.table
        px = res.info["pixel_um"][1]
        for nid, y, x in zip(t.nucleus_id, t.y_um / px, t.x_um / px, strict=True):
            ax.text(x, y, str(int(nid)), color="white", fontsize=fontsize, ha="center", va="center",
                    path_effects=HALO, zorder=4)


def _marker_radius_px(res: ImageResult, foci: pd.DataFrame) -> np.ndarray:
    """About twice the focus radius (from its half-maximum area), between 4 px and the largest focus diameter.

    The cap matters for dim foci on a bright nucleus, whose half-maximum region can fill the measuring window.
    """
    d = res.params.detection
    px = res.info["pixel_um"][1]
    r_um = np.sqrt(foci.area_um2.to_numpy(float) / np.pi)
    return np.clip(2 * r_um / px, 4.0, max(4.0, d.diameter_max_um / px))


def _near_boundary(comp: np.ndarray, foci: pd.DataFrame) -> np.ndarray:
    """Foci whose centre pixel is within 1 px of another compartment."""
    if foci.empty:
        return np.zeros(0, bool)
    ny, nx = comp.shape
    y = np.clip(np.rint(foci.y_px.to_numpy()).astype(int), 0, ny - 1)
    x = np.clip(np.rint(foci.x_px.to_numpy()).astype(int), 0, nx - 1)
    own = comp[y, x]
    near = np.zeros(len(foci), bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near |= comp[np.clip(y + dy, 0, ny - 1), np.clip(x + dx, 0, nx - 1)] != own
    return near


def _groups(foci: pd.DataFrame) -> dict[str, np.ndarray]:
    counted = foci.counted.to_numpy(bool)
    comp = foci.compartment.to_numpy()
    return {"nucleus": counted & (comp == "nucleus"), "cytoplasm": counted & (comp == "cytoplasm"),
            "excluded": ~counted | (comp == "outside")}


def _save(fig: Figure, path: Path) -> Path:
    fig.savefig(path)
    log.debug("wrote %s", path)
    return path


# ---------------------------------------------------------------------------------------------- figures
def overlay(res: ImageResult, ch: str, img: np.ndarray, foci: pd.DataFrame, path: Path | None) -> Path | Figure:
    """Foci image with outlines, IDs and compartment-coded hollow markers.

    With ``path=None`` the figure is returned instead of saved (GUI preview).
    """
    n = _groups(foci)
    fig, ax, s = _canvas(img.shape, [
        f"{res.image}  {ch}",
        f"counted: {int(n['nucleus'].sum())} nucleus (circles), {int(n['cytoplasm'].sum())} cytoplasm (squares); "
        f"not counted or outside: {int(n['excluded'].sum())} (crosses)",
        f"nuclei blue, cells yellow, {_grey_means(res)} grey; dashed marker = within 1 px of a compartment boundary"])
    ax.imshow(_grey(img), cmap="gray", interpolation="nearest")
    _draw_outlines(ax, res)
    r = _marker_radius_px(res, foci)
    near = _near_boundary(res.compartments, foci)
    pt = 72 / fig.dpi * s  # points per image pixel
    for name, mask in _groups(foci).items():
        marker, colour = MARKERS[name]
        for dashed in (False, True):
            m = mask & (near == dashed)
            if not m.any():
                continue
            size = (2 * r[m] * pt) ** 2
            if marker == "x":
                ax.scatter(foci.x_px[m], foci.y_px[m], s=size * 0.5, marker="x", c=colour, linewidths=1.0)
            else:
                ax.scatter(foci.x_px[m], foci.y_px[m], s=size, marker=marker, facecolors="none", edgecolors=colour,
                           linewidths=1.0, linestyles="--" if dashed else "-")
    _label_ids(ax, res, fontsize=_font(img.shape) * 1.3)
    return fig if path is None else _save(fig, path)


def phase_panel(res: ImageResult, path: Path) -> Path:
    """Phase image used for the cells, with cell and nucleus outlines, IDs and the QC warnings."""
    cr = res.cells_result
    assert cr is not None and res.data is not None
    plane = res.data.channel(res.info["channels"]["phase"])
    lines = [f"{res.image}  phase  cells: {len(cr.table)} ({cr.method})",
             f"cells yellow, nuclei blue, {_grey_means(res)} grey"]
    lines += [f"! {w}" for w in cr.warnings]
    fig, ax, s = _canvas(plane.shape, lines)
    ax.imshow(_grey(plane, 0.5, 99.5), cmap="gray", interpolation="nearest")
    _draw_outlines(ax, res)
    _label_ids(ax, res, fontsize=_font(plane.shape) * 1.3)
    multi = cr.table[cr.table.multinucleated]
    px = res.info["pixel_um"][1]
    for y, x in zip(multi.y_um / px, multi.x_um / px, strict=True):
        ax.text(x, y + 12 * s, "multi", color=ORANGE, fontsize=_font(plane.shape) * 0.8, ha="center",
                path_effects=HALO, zorder=4)
    return _save(fig, path)


def _wrap(lines: list[str], width: int) -> list[str]:
    import textwrap

    out: list[str] = []
    for ln in lines:
        out += textwrap.wrap(ln, width) or [""]
    return out


def figure_rgba(fig: Figure) -> np.ndarray:
    """Render a figure to an (H, W, 4) uint8 array (used by the GUI preview)."""
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def brightness(res: ImageResult, ch: str, foci: pd.DataFrame, path: Path) -> Path:
    """QC histogram of focus brightness above local background (log scale), with the gate if used."""
    fig = Figure(figsize=(7, 3.5), dpi=120, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    amp = np.clip(foci.peak_intensity - foci.local_background, 1e-3, None).to_numpy(float)
    if len(amp):
        nb = int(np.clip(2 * np.sqrt(len(amp)), 10, 60))
        bins = np.logspace(np.log10(amp.min()), np.log10(amp.max() * 1.01), nb)
        for comp, colour in (("nucleus", ORANGE), ("cytoplasm", GREEN), ("outside", VERMILLION)):
            a = amp[(foci.compartment == comp).to_numpy()]
            if len(a):
                ax.hist(a, bins=bins, histtype="step", color=colour, linewidth=1.5, label=f"{comp} (n={len(a)})")
        ax.set_xscale("log")
        ax.legend(fontsize=8, frameon=False)
    thr = res.info.get("channels", {}).get("foci", {}).get(ch, {}).get("gate_threshold")
    if thr:
        ax.axvline(thr, color="black", linestyle="--", label="brightness gate")
        ax.text(thr, ax.get_ylim()[1] * 0.95, " gate", va="top", fontsize=8)
    ax.set_xlabel("peak above local background (camera units, log scale)")
    ax.set_ylabel("foci")
    ax.set_title(f"{res.image}  {ch}  focus brightness (two peaks can mean a dim artefact population)",
                 fontsize=9)
    return _save(fig, path)
