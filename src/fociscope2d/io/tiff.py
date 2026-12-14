"""TIFF, OME-TIFF and ImageJ hyperstack reader (tifffile)."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import tifffile

from fociscope2d.errors import ReaderError
from fociscope2d.io.model import ImageData, plausible_um, to_cyx, unit_factor

log = logging.getLogger(__name__)


def read_tiff(path: Path, series: int = 0, axes: str | None = None) -> ImageData:
    """Read a TIFF file. Large uncompressed files are memory-mapped instead of loaded."""
    try:
        tf = tifffile.TiffFile(path)
    except Exception as exc:  # noqa: BLE001 - tifffile raises many types
        raise ReaderError(f"{path.name}: cannot open as TIFF ({exc}).") from exc
    with tf:
        if series >= len(tf.series):
            raise ReaderError(f"{path.name}: has {len(tf.series)} image series; series {series} requested.")
        s = tf.series[series]
        src_axes = s.axes
        notes: list[str] = []
        names: list[str] = []
        pixel: list[float | None] = [None, None]
        if tf.is_ome:
            names, pixel = _ome_meta(tf.ome_metadata, series)
        elif tf.is_imagej:
            pixel = _imagej_pixel(tf)
        else:
            pixel = _plain_pixel(tf, notes)
        try:
            arr = tf.asarray(series=series, out="memmap") if s.dataoffset is not None else s.asarray()
        except Exception:  # noqa: BLE001 - fall back to a normal read
            arr = s.asarray()

    use_axes = axes.upper() if axes else src_axes
    if axes is None and any(a in use_axes for a in "QI"):
        raise ReaderError(f"{path.name}: axis order unknown (shape {tuple(arr.shape)}). Give it with "
                          "--axes, for example CYX.")
    data, ax_notes = to_cyx(arr, use_axes, path, series)
    notes += ax_notes
    if not names or len(names) != data.shape[0]:
        names = [f"C{i}" for i in range(data.shape[0])]
    size = None
    if all(v is not None for v in pixel):
        size = tuple(float(v) for v in pixel)  # type: ignore[arg-type]
    return ImageData(data=data, channel_names=names, pixel_um=size, path=path, source_axes=use_axes,
                     reader="tifffile (OME)" if tf.is_ome else "tifffile (ImageJ)" if tf.is_imagej
                     else "tifffile", notes=notes)


def _ome_meta(xml: str | None, series: int) -> tuple[list[str], list[float | None]]:
    if not xml:
        return [], [None, None]
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return [], [None, None]
    ns = {"ome": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
    pre = "ome:" if ns else ""
    images = root.findall(f"{pre}Image", ns)
    if series >= len(images):
        return [], [None, None]
    pix = images[series].find(f"{pre}Pixels", ns)
    if pix is None:
        return [], [None, None]
    pixel: list[float | None] = []
    for ax in ("Y", "X"):
        val = pix.get(f"PhysicalSize{ax}")
        f = unit_factor(pix.get(f"PhysicalSize{ax}Unit", "µm"))
        um = float(val) * f if (val is not None and f is not None) else None
        pixel.append(um if plausible_um(um) else None)
    names = [c.get("Name") or c.get("ID") or "" for c in pix.findall(f"{pre}Channel", ns)]
    names = [n if n else f"C{i}" for i, n in enumerate(names)]
    return names, pixel


def _res_um(page: Any, factor: float | None) -> tuple[float | None, float | None]:
    out = []
    for tag in ("YResolution", "XResolution"):
        t = page.tags.get(tag)
        if t is None or factor is None:
            out.append(None)
            continue
        num, den = t.value
        res = num / den if den else 0
        um = factor / res if res > 0 else None
        out.append(um if plausible_um(um) else None)
    return out[0], out[1]


def _imagej_pixel(tf: tifffile.TiffFile) -> list[float | None]:
    meta = tf.imagej_metadata or {}
    factor = unit_factor(meta.get("unit"))
    y, x = _res_um(tf.pages[0], factor)
    return [y, x]


def _plain_pixel(tf: tifffile.TiffFile, notes: list[str]) -> list[float | None]:
    page = tf.pages[0]
    unit = page.tags.get("ResolutionUnit")
    code = int(unit.value) if unit is not None else 1
    factor = {2: 25400.0, 3: 10000.0}.get(code)
    y, x = _res_um(page, factor)
    if x is not None:
        notes.append("pixel size taken from TIFF resolution tags; check it")
    return [y, x]
