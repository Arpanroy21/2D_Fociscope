"""In-memory image model shared by all readers."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fociscope2d.errors import MetadataError, ReaderError

log = logging.getLogger(__name__)

UNIT_TO_UM = {
    "um": 1.0, "µm": 1.0, "μm": 1.0, "micron": 1.0, "microns": 1.0, "micrometer": 1.0, "\\u00b5m": 1.0,
    "nm": 1e-3, "nanometer": 1e-3, "mm": 1e3, "millimeter": 1e3, "cm": 1e4, "m": 1e6, "meter": 1e6,
}


@dataclass
class ImageData:
    """A multichannel image, always with axes (C, Y, X).

    ``data`` may be a numpy memmap for large uncompressed files; use :meth:`channel` to get one
    channel as float32 in memory.
    """

    data: Any
    channel_names: list[str]
    pixel_um: tuple[float, float] | None
    path: Path
    source_axes: str
    reader: str
    notes: list[str] = field(default_factory=list)
    name: str | None = None
    """Image name for the tables; ``None`` uses the file name."""

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(s) for s in self.data.shape)  # type: ignore[return-value]

    @property
    def n_channels(self) -> int:
        return self.shape[0]

    def channel(self, index: int) -> np.ndarray:
        """Return channel ``index`` as a float32 (Y, X) array."""
        return np.asarray(self.data[index], dtype=np.float32)

    def require_pixel(self, override: tuple[float, float] | None = None) -> tuple[float, float]:
        """Pixel size (y, x) in microns: the override if given, else the metadata value."""
        if override is not None:
            return tuple(float(v) for v in override)  # type: ignore[return-value]
        if self.pixel_um is None:
            raise MetadataError(
                f"{self.path.name}: pixel size not found in the file metadata. Give it with "
                "--pixel-size Y X (microns) or Params(pixel_size_um=(y, x)).")
        return self.pixel_um

    def describe(self) -> dict[str, Any]:
        """Short summary used by ``fociscope2d info`` and the GUI."""
        c, y, x = self.shape
        return {"file": str(self.path), "reader": self.reader, "source_axes": self.source_axes,
                "channels": c, "y": y, "x": x, "dtype": str(self.data.dtype),
                "channel_names": list(self.channel_names), "pixel_um_yx": self.pixel_um,
                "notes": list(self.notes)}


def to_cyx(arr: Any, axes: str, path: Path, series_index: int = 0) -> tuple[Any, list[str]]:
    """Reorder an array with named ``axes`` to (C, Y, X).

    Time, scene and position axes keep index 0 (with a note); RGB samples (``S``) become channels.
    A file with more than one image plane per channel is refused: only single images are analysed.
    """
    axes = axes.upper()
    if len(axes) != arr.ndim:
        raise ReaderError(f"{path.name}: axes '{axes}' do not match data with {arr.ndim} dimensions "
                          f"{tuple(arr.shape)}.")
    notes: list[str] = []
    index: list[Any] = []
    keep: list[str] = []
    for ax, n in zip(axes, arr.shape, strict=True):
        if ax in "CYX":
            index.append(slice(None))
            keep.append(ax)
        elif ax == "S":
            if "C" in axes and arr.shape[axes.index("C")] > 1:
                raise ReaderError(f"{path.name}: both C and S (RGB) axes are present; not supported.")
            index.append(slice(None))
            keep.append("C")
        elif n == 1:
            index.append(0)
        elif ax == "Z":
            raise ReaderError(f"{path.name}: has {n} image planes per channel. fociscope2d analyses single "
                              "images only; save the plane you want as its own file.")
        elif ax in "TRPMV":
            idx = series_index if ax in "PMRV" else 0
            if idx >= n:
                raise ReaderError(f"{path.name}: series {idx} requested but axis {ax} has {n} entries.")
            index.append(idx)
            notes.append(f"axis {ax} has {n} entries; using index {idx}")
        else:
            raise ReaderError(
                f"{path.name}: cannot interpret axis '{ax}' (length {n}) in '{axes}'. Give the axis "
                "order with --axes (for example CYX).")
    out = arr[tuple(index)]
    if "C" not in keep:
        out = out[np.newaxis]
        keep.insert(0, "C")
    order = [keep.index(a) for a in "CYX"]
    out = np.transpose(out, order) if order != [0, 1, 2] else out
    for n in notes:
        log.warning("%s: %s", path.name, n)
    return out, notes


def unit_factor(unit: str | None) -> float | None:
    """Microns per given unit, or ``None`` when the unit is unknown or not physical."""
    if unit is None:
        return None
    return UNIT_TO_UM.get(str(unit).strip().lower())


def plausible_um(value: float | None) -> bool:
    """A pixel size between 1 nm and 100 um."""
    return value is not None and np.isfinite(value) and 1e-3 <= value <= 100
