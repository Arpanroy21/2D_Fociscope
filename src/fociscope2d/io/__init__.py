"""Image reading: one entry point for all supported formats."""

from __future__ import annotations

from pathlib import Path

from fociscope2d.errors import ChannelError, ReaderError
from fociscope2d.io.channels import ChannelSet, find_channel_files, group_channel_files, read_channel_set
from fociscope2d.io.model import ImageData
from fociscope2d.io.tiff import read_tiff
from fociscope2d.io.vendor import read_czi, read_lif, read_nd2

READERS = {
    ".tif": read_tiff, ".tiff": read_tiff, ".ome.tif": read_tiff, ".ome.tiff": read_tiff,
    ".nd2": read_nd2, ".lif": read_lif, ".lof": read_lif, ".czi": read_czi,
}
"""File suffix to reader function."""


def is_supported(path: str | Path) -> bool:
    """True if the file has a suffix fociscope2d can read."""
    name = Path(path).name.lower()
    return any(name.endswith(s) for s in READERS)


def read_image(path: str | Path | ChannelSet, series: int = 0, axes: str | None = None) -> ImageData:
    """Read an image file into an :class:`ImageData` with axes (C, Y, X).

    Args:
        path: TIFF/OME-TIFF/ImageJ TIFF, or ND2, LIF, CZI with the matching optional extra installed.
        series: image, scene or position index inside multi-image files.
        axes: axis order override (for example ``"CYX"``) for files without axis metadata.

    A :class:`ChannelSet` (one file per channel) is read into a single multichannel image.
    """
    if isinstance(path, ChannelSet):
        return read_channel_set(path, series=series, axes=axes)
    p = Path(path)
    if not p.is_file():
        raise ReaderError(f"File not found: {p}")
    name = p.name.lower()
    for suffix, reader in sorted(READERS.items(), key=lambda kv: -len(kv[0])):
        if name.endswith(suffix):
            return reader(p, series=series, axes=axes)
    raise ReaderError(f"{p.name}: unsupported file type. Supported: {', '.join(sorted(set(READERS)))}.")


def read_metadata(path: str | Path | ChannelSet, series: int = 0, axes: str | None = None) -> dict:
    """Describe an image (channels, names, shape, pixel size) without analysing it."""
    return read_image(path, series=series, axes=axes).describe()


def resolve_channel(spec: int | str, names: list[str], role: str = "channel") -> int:
    """Turn a channel given by index or name into an index.

    Names match exactly first, then case-insensitively. Errors list the available channels.
    """
    available = ", ".join(f"{i}={n}" for i, n in enumerate(names))
    if isinstance(spec, int) or (isinstance(spec, str) and spec.lstrip("-").isdigit()):
        idx = int(spec)
        if not 0 <= idx < len(names):
            raise ChannelError(f"{role} channel {idx} does not exist; the image has {len(names)} "
                               f"channels ({available}).")
        return idx
    if spec in names:
        return names.index(spec)
    lower = [n.lower() for n in names]
    if spec.lower() in lower:
        return lower.index(spec.lower())
    raise ChannelError(f"{role} channel '{spec}' not found. Available: {available}.")


__all__ = [
    "ChannelSet", "ImageData", "find_channel_files", "group_channel_files", "is_supported", "read_image",
    "read_metadata", "resolve_channel",
]
