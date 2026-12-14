"""Writing results: tables, params.json, run.log, label images (figures come from :mod:`fociscope2d.figures`)."""

from __future__ import annotations

import contextlib
import logging
import platform
import sys
from collections.abc import Iterator
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from fociscope2d import __version__
from fociscope2d.params import Params
from fociscope2d.pipeline import ImageResult

log = logging.getLogger(__name__)

_DEPENDENCIES = ("numpy", "scipy", "scikit-image", "pandas", "matplotlib", "tifffile", "cellpose", "nd2",
                 "liffile", "czifile")


def new_run_dir(out_dir: str | Path) -> Path:
    """Create ``out_dir/fociscope2d_<YYYYMMDD-HHMMSS>`` (with a suffix if that exists)."""
    base = Path(out_dir) / f"fociscope2d_{datetime.now():%Y%m%d-%H%M%S}"
    path, k = base, 1
    while path.exists():
        k += 1
        path = base.with_name(f"{base.name}_{k}")
    path.mkdir(parents=True)
    return path


class _Forward(logging.Handler):
    """Pass records on to the parent loggers' handlers, at the level they were set to before the run."""

    def __init__(self, logger: logging.Logger, level: int) -> None:
        super().__init__(level)
        self.target = logger.parent

    def emit(self, record: logging.LogRecord) -> None:
        # callHandlers, not handle: Logger.handle refuses records while another logger is mid-handle
        if self.target is not None:
            self.target.callHandlers(record)


@contextlib.contextmanager
def run_log(run_dir: Path) -> Iterator[Path]:
    """Copy fociscope2d log records (INFO and up) to ``run_dir/run.log`` while the block runs.

    The console keeps the verbosity the caller set: records below that level go to the file only.
    """
    path = run_dir / "run.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger = logging.getLogger("fociscope2d")
    old_level, old_propagate = logger.level, logger.propagate
    forward = _Forward(logger, logger.getEffectiveLevel()) if old_propagate else None
    logger.setLevel(min(logging.INFO, logger.getEffectiveLevel()))
    logger.addHandler(handler)
    if forward is not None:
        logger.propagate = False
        logger.addHandler(forward)
    try:
        yield path
    finally:
        logger.removeHandler(handler)
        if forward is not None:
            logger.removeHandler(forward)
        logger.setLevel(old_level)
        logger.propagate = old_propagate
        handler.close()


def write_outputs(results: ImageResult | list[ImageResult], out_dir: str | Path) -> Path:
    """Write the results of :func:`~fociscope2d.analyze_image` into ``out_dir`` (created if needed).

    Per image: a subfolder with the count table, foci table, label images and figures. In ``out_dir``:
    ``summary.csv`` and ``params.json``.
    """
    items = [results] if isinstance(results, ImageResult) else list(results)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for r in items:
        write_image_outputs(r, out)
    summary = pd.concat([r.summary for r in items], ignore_index=True) if items else pd.DataFrame()
    params = items[0].params if items else Params()
    write_run_files(out, params, summary, [r.info for r in items], {})
    return out


def write_image_outputs(res: ImageResult, run_dir: Path) -> Path:
    """Write one image's files into ``run_dir/<image>/`` and return that folder."""
    folder = run_dir / res.image
    k = 1
    while folder.exists() and any(folder.iterdir()):
        k += 1
        folder = run_dir / f"{res.image}_{k}"
    folder.mkdir(parents=True, exist_ok=True)
    table = "cells_counts.csv" if res.has_phase else "nuclei_counts.csv"
    res.cells.to_csv(folder / table, index=False)
    res.foci.to_csv(folder / "foci_table.csv", index=False)
    if res.params.output.label_images:
        pixel = res.info.get("pixel_um", (1.0, 1.0))
        _write_labels(folder / "nuclei_labels.tif", res.nuclei_labels, pixel)
        if res.cell_labels is not None:
            _write_labels(folder / "cells_labels.tif", res.cell_labels, pixel)
    try:
        from fociscope2d.figures import write_figures
    except ImportError:  # figures arrive in a later milestone
        write_figures = None
    if write_figures is not None:
        write_figures(res, folder)
    log.info("%s: outputs written to %s", res.image, folder)
    return folder


def write_run_files(run_dir: Path, params: Params, summary: pd.DataFrame, infos: list[dict],
                    failed: dict[str, str]) -> None:
    """``summary.csv`` and ``params.json`` (all parameters, versions and per-image run details)."""
    summary.to_csv(run_dir / "summary.csv", index=False)
    params.to_json(run_dir / "params.json", fociscope2d_version=__version__, python=sys.version.split()[0],
                   platform=platform.platform(), dependencies=_versions(), count_in=list(params.count_in or ()),
                   created=datetime.now().isoformat(timespec="seconds"), images=infos, failed=failed)


def _versions() -> dict[str, str]:
    out = {}
    for name in _DEPENDENCIES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            continue
    return out


def _write_labels(path: Path, labels: np.ndarray, pixel: tuple[float, float] | list[float]) -> None:
    """Label image as an ImageJ TIFF (uint16) with the pixel size, so Fiji shows microns."""
    import tifffile

    lab = np.asarray(labels)
    if lab.max() > 65535:
        log.warning("%s: more than 65535 labels, written as 32-bit", path.name)
        tifffile.imwrite(path, lab.astype(np.int32), compression="zlib")
        return
    tifffile.imwrite(path, lab.astype(np.uint16), imagej=True, metadata={"axes": "YX", "unit": "um"},
                     compression="zlib", resolution=(1.0 / float(pixel[1]), 1.0 / float(pixel[0])))
