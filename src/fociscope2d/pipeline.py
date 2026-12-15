"""The analysis pipeline: one image (:func:`analyze_image`) or many (:func:`analyze_batch`).

The CLI and the GUI call these functions; they hold no analysis logic of their own.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fociscope2d.assign import (
    assign_foci,
    channel_label,
    compartment_map,
    count_table,
    excluded_objects,
    summary_rows,
)
from fociscope2d.detect import detect_foci
from fociscope2d.errors import FociscopeError, ParameterError
from fociscope2d.io import ChannelSet, group_channel_files, is_supported, read_image, resolve_channel
from fociscope2d.io.model import ImageData
from fociscope2d.outlines import labels_from_outlines, load_outlines, outline_path
from fociscope2d.params import Params
from fociscope2d.segment import CellsResult, NucleiResult, segment_cells, segment_nuclei
from fociscope2d.segment.cells import drawn_cells
from fociscope2d.segment.nuclei import drawn_nuclei

log = logging.getLogger(__name__)


@dataclass
class ImageResult:
    """Everything :func:`analyze_image` found in one image. No files are written."""

    image: str
    """Image name (file stem) used in the tables."""
    params: Params
    cells: pd.DataFrame
    """cells_counts (with phase) or nuclei_counts (without), one row per cell or nucleus."""
    foci: pd.DataFrame
    """foci_table: one row per focus and channel, with compartment, counted and excluded_reason."""
    summary: pd.DataFrame
    """One row per foci channel."""
    nuclei_labels: np.ndarray
    cell_labels: np.ndarray | None
    compartments: np.ndarray
    """(Y, X) uint8: 0 outside, 1 nucleus, 2 cytoplasm."""
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
    """Run details for params.json: path, pixel size and source, channels."""
    data: ImageData | None = None
    """The image itself (kept for the figures)."""
    channels: dict[str, int] = field(default_factory=dict)
    """Foci channel label -> channel index."""
    nuclei: NucleiResult | None = None
    cells_result: CellsResult | None = None

    @property
    def has_phase(self) -> bool:
        return self.cell_labels is not None

def analyze_image(image: str | Path | ImageData | ChannelSet, params: Params) -> ImageResult:
    """Analyse one image: segment nuclei (and cells), detect foci per channel, assign and count."""
    params.validate()
    t0 = time.time()
    data = image if isinstance(image, ImageData) else read_image(image, series=params.series, axes=params.axes)
    name = data.name or (Path(data.path).stem if data.path else "image")
    if name.endswith(".ome"):
        name = name[:-4]
    pixel = data.require_pixel(params.pixel_size_um)
    names = list(data.channel_names)
    dapi_i = resolve_channel(params.dapi, names, "DAPI")
    foci_i = [resolve_channel(c, names, "foci") for c in params.foci]
    phase_i = resolve_channel(params.phase, names, "phase") if params.phase is not None else None
    labels: dict[str, int] = {}
    for i in foci_i:
        lab = channel_label(names[i] if i < len(names) else "", i)
        labels[lab if lab not in labels else f"{lab}_c{i}"] = i
    log.info("%s: shape %s, pixel %s um, DAPI c%d, foci %s, phase %s", name, data.shape,
             tuple(round(v, 4) for v in pixel), dapi_i, foci_i, phase_i)

    notes: list[str] = list(data.notes)
    warns: list[str] = []
    nucleus_params = dataclasses.replace(params.nucleus, drop_border=False)
    dapi = data.channel(dapi_i)
    # nuclei at the edge are kept here (they seed the cells); the border rule is applied at counting
    if params.nucleus.method == "manual":
        nuclei = drawn_nuclei(_drawn_labels(data, name, dapi.shape, "nuclei"), pixel)
        notes += nuclei.notes
    else:
        nuclei = segment_nuclei(dapi, pixel, nucleus_params)
    cells = None
    if phase_i is not None and params.cells.method == "manual":
        cells = drawn_cells(_drawn_labels(data, name, dapi.shape, "cells"), nuclei.labels, pixel[1], params.cells)
        notes += cells.notes
        warns += cells.warnings
    elif phase_i is not None:
        cells = segment_cells(data.channel(phase_i), nuclei.labels, pixel[1], params.cells, dapi=dapi)
        notes += cells.notes
        warns += cells.warnings
    else:
        notes.append("no phase channel: foci are counted in nuclei only (no cell or cytoplasm counts)")
        log.info("no phase channel: counting in nuclei only")
    del dapi
    comp = compartment_map(nuclei.labels, cells.labels if cells is not None else None)

    tables = []
    info_ch: dict[str, Any] = {}
    for lab, i in labels.items():
        res = detect_foci(data.channel(i), pixel, params.detection, params.performance, compartments=comp)
        notes += [f"{lab}: {n}" for n in res.notes]
        info_ch[lab] = {"index": i, "n_candidates": res.n_candidates, "noise_sd": res.noise_sd,
                        "gate_threshold": res.gate_threshold}
        tables.append(assign_foci(res.table, name, lab, comp, nuclei, cells, params))
    foci = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    counts = count_table(name, foci, list(labels), nuclei, cells, params, pixel[1])
    nuc_drop, cell_drop = excluded_objects(nuclei, cells, params)
    if cells is not None and cells.method == "manual":
        if nuc_drop:
            notes.append(f"{len(nuc_drop)} nuclei outside the drawn cells not counted")
    elif nuc_drop or cell_drop:
        what = f"{len(cell_drop)} cells" if cells is not None else f"{len(nuc_drop)} nuclei"
        notes.append(f"{what} touching the image edge excluded from the counts (their foci stay in the foci table)")
        log.info("%s: %s", name, notes[-1])
    summary = summary_rows(name, foci, counts, list(labels), nuclei, cells, params, len(warns))

    info = {
        "image": name, "path": str(data.path) if data.path else None, "reader": data.reader,
        "files": [str(f) for _, f in image.files] if isinstance(image, ChannelSet) else None,
        "shape_cyx": list(data.shape),
        "pixel_um": list(pixel), "pixel_source": "override" if params.pixel_size_um else "metadata",
        "channels": {"dapi": dapi_i, "phase": phase_i, "foci": info_ch, "names": names},
        "cell_method": params.cells.method if cells is not None else None,
        "seconds": round(time.time() - t0, 1),
    }
    log.info("%s: done in %.1f s (%d foci, %d rows)", name, time.time() - t0, len(foci), len(counts))
    return ImageResult(image=name, params=params, cells=counts, foci=foci, summary=summary,
                       nuclei_labels=nuclei.labels, cell_labels=cells.labels if cells is not None else None,
                       compartments=comp, warnings=warns, notes=notes, info=info, data=data, channels=labels,
                       nuclei=nuclei, cells_result=cells)


def _drawn_labels(data: ImageData, name: str, shape: tuple[int, int], kind: str = "cells") -> np.ndarray:
    """The hand-drawn cells or nuclei of one image, from the file saved next to it."""
    path = outline_path(Path(data.path).parent, name, kind) if data.path else None
    what = "cell" if kind == "cells" else "nucleus"
    if path is None or not path.is_file():
        raise ParameterError(f"No {what} boundaries drawn for {name}. Draw them in the window "
                             f"(Draw {what} boundaries), or choose to find them automatically.")
    labels = labels_from_outlines(load_outlines(path, shape, kind), shape)
    if not labels.any():
        raise ParameterError(f"{path.name} holds no {what} boundary.")
    return labels


def find_images(inputs: str | Path | list[str | Path]) -> list[Path]:
    """Expand files and folders into a list of supported images.

    Folders are searched including their subfolders. Hidden folders and fociscope2d's own result folders
    are skipped, so earlier outputs (label images and the like) are never analysed again.
    """
    items = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    found: list[Path] = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            found += _images_under(p)
        elif p.exists():
            found.append(p)
        else:
            raise ParameterError(f"Input not found: {p}")
    if not found:
        raise ParameterError(f"No supported images found in {', '.join(map(str, items))}.")
    return found


def _images_under(folder: Path) -> list[Path]:
    found = []
    for f in sorted(folder.iterdir()):
        if f.name.startswith("."):
            continue
        if f.is_dir():
            if not (f.is_symlink() or f.name.startswith("fociscope2d_") or (f / "params.json").exists()):
                found += _images_under(f)
        elif is_supported(f):
            found.append(f)
    return found


@dataclass
class BatchResult:
    """What :func:`analyze_batch` wrote."""

    run_dir: Path
    summary: pd.DataFrame
    failed: dict[str, str]
    """Image path -> error message, for images that could not be analysed."""


def analyze_batch(inputs: str | Path | list[str | Path] | list[ChannelSet], params: Params, out_dir: str | Path,
                  progress: Callable[[int, int, str], None] | None = None,
                  should_stop: Callable[[], bool] | None = None) -> BatchResult:
    """Analyse files and folders and write everything into ``out_dir/fociscope2d_<timestamp>/``.

    Images are processed one at a time and their outputs written straight away, so memory use stays
    that of one image. An image that fails is logged and skipped; the others still run.

    When the images come from more than one folder (for example one folder per condition), results are
    grouped in subfolders of the same names and ``summary.csv`` gets a ``folder`` column.

    Args:
        progress: called as ``progress(done, total, image_name)`` before each image and at the end.
        should_stop: checked between images; returning True ends the batch early (already written
            images and the summary are kept).
    """
    from fociscope2d.outputs import new_run_dir, run_log, write_image_outputs, write_run_files

    params.validate()
    ready = [i for i in inputs if isinstance(i, ChannelSet)] if isinstance(inputs, list) else []
    paths = [] if ready else find_images(inputs)
    problems: dict[str, str] = {}
    if ready:  # the channel files of each image have already been matched up
        sources, folders, names = ready, [s.folder for s in ready], [s.name for s in ready]
    elif params.channel_files:
        sources, problems = group_channel_files(paths, params.channel_files)
        if not sources:
            raise ParameterError("No complete set of channel files found for the endings "
                                 f"{', '.join(params.channel_files)}. " + "; ".join(
                                     f"{Path(k).name}: {v}" for k, v in list(problems.items())[:4]))
        folders = [s.folder for s in sources]
        names = [s.name for s in sources]
    else:
        sources = paths
        folders = [p.resolve().parent for p in paths]
        names = [p.name for p in paths]
    run_dir = new_run_dir(out_dir)
    summaries: list[pd.DataFrame] = []
    infos: list[dict] = []
    failed: dict[str, str] = dict(problems)
    grouped = len(set(folders)) > 1
    with run_log(run_dir):
        log.info("fociscope2d run: %d image(s) -> %s", len(sources), run_dir)
        for key, why in problems.items():
            log.error("%s: %s", Path(key).name, why)
        done = 0
        for i, source in enumerate(sources):
            if should_stop is not None and should_stop():
                log.warning("batch cancelled after %d of %d image(s)", i, len(sources))
                break
            if progress is not None:
                progress(i, len(sources), names[i])
            try:
                res = analyze_image(source, params)
            except FociscopeError as exc:
                log.error("%s: %s", names[i], exc)
                failed[str(folders[i] / names[i])] = str(exc)
                done += 1
                continue
            folder = folders[i].name if grouped else ""
            write_image_outputs(res, run_dir / folder)
            if grouped:
                res.summary.insert(1, "folder", folder)
            summaries.append(res.summary)
            infos.append(res.info)
            done += 1
            del res
        if progress is not None:
            progress(done, len(sources), "")
        summary = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
        write_run_files(run_dir, params, summary, infos, failed)
        if failed:
            log.warning("%d image(s) failed: %s", len(failed), ", ".join(Path(p).name for p in failed))
    return BatchResult(run_dir=run_dir, summary=summary, failed=failed)
