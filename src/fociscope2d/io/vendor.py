"""Optional readers for proprietary formats: ND2 (nd2), LIF (liffile), CZI (czifile).

Each reader is imported only when a file of that type is opened, so the base install stays light.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np

from fociscope2d.errors import ReaderError
from fociscope2d.io.model import ImageData, plausible_um, to_cyx

_EXTRA = {"nd2": "nd2", "liffile": "lif", "czifile": "czi"}


def _import(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ReaderError(
            f"Reading this format needs the optional package '{module}'. Install it with "
            f"pip install 'fociscope2d[{_EXTRA[module]}]'.") from exc


def _spacing_um(coords: Any, dim: str) -> float | None:
    """Pixel spacing from a coordinate array (metres or microns) in microns."""
    try:
        c = np.asarray(coords[dim], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    if c.size < 2:
        return None
    step = float(np.median(np.diff(c)))
    step = abs(step)
    um = step * 1e6 if step < 1e-3 else step
    return um if plausible_um(um) else None


def read_nd2(path: Path, series: int = 0, axes: str | None = None) -> ImageData:
    nd2 = _import("nd2")
    with nd2.ND2File(path) as f:
        dims = "".join(f.sizes.keys())
        arr = f.asarray()
        vs = f.voxel_size()
        names: list[str] = []
        try:
            names = [ch.channel.name for ch in (f.metadata.channels or [])]
        except AttributeError:
            pass
    pixel = (float(vs.y), float(vs.x))
    data, notes = to_cyx(arr, axes or dims, path, series)
    if len(names) != data.shape[0]:
        names = [f"C{i}" for i in range(data.shape[0])]
    ok = all(plausible_um(v) for v in pixel)
    return ImageData(data, names, pixel if ok else None, path, axes or dims, "nd2", notes)


def read_lif(path: Path, series: int = 0, axes: str | None = None) -> ImageData:
    liffile = _import("liffile")
    with liffile.LifFile(path) as lif:
        images = list(lif.images)
        if series >= len(images):
            raise ReaderError(f"{path.name}: has {len(images)} images; series {series} requested.")
        im = images[series]
        dims = "".join(str(d) for d in im.dims)
        arr = im.asarray()
        coords = im.coords
        names = _lif_channel_names(im)
    data, notes = to_cyx(arr, axes or dims, path, 0)
    pixel = (_spacing_um(coords, "Y"), _spacing_um(coords, "X"))
    if len(names) != data.shape[0]:
        names = [f"C{i}" for i in range(data.shape[0])]
    size = pixel if all(v is not None for v in pixel) else None
    return ImageData(data, names, size, path, axes or dims, "liffile", notes)  # type: ignore[arg-type]


def _lif_channel_names(im: Any) -> list[str]:
    try:
        coords = im.coords
        if "C" in coords:
            return [str(c) for c in coords["C"]]
    except (AttributeError, TypeError, KeyError):
        pass
    return []


def read_czi(path: Path, series: int = 0, axes: str | None = None) -> ImageData:
    czifile = _import("czifile")
    with czifile.CziFile(path) as czi:
        scenes = list(czi.scenes.values()) if czi.scenes else [czi]
        if series >= len(scenes):
            raise ReaderError(f"{path.name}: has {len(scenes)} scenes; scene {series} requested.")
        im = scenes[series]
        dims = "".join(str(d) for d in im.dims)
        arr = im.asarray()
        coords = im.coords
        try:
            names = [str(n) for n in im.channels.keys()]
        except AttributeError:
            names = []
    data, notes = to_cyx(arr, axes or dims, path, 0)
    pixel = (_spacing_um(coords, "Y"), _spacing_um(coords, "X"))
    if len(names) != data.shape[0]:
        names = [f"C{i}" for i in range(data.shape[0])]
    size = pixel if all(v is not None for v in pixel) else None
    return ImageData(data, names, size, path, axes or dims, "czifile", notes)  # type: ignore[arg-type]
