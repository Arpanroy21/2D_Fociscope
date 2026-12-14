"""Images whose channels are saved as separate files, for example ``cell1_DAPI.tif`` and ``cell1_DsRed.tif``.

The user names the *endings* (here ``DAPI`` and ``DsRed``). Files in one folder whose names differ only
in that ending belong to one image. A folder holding just ``DAPI.tif`` and ``DsRed.tif`` also works; the
image is then named after the folder.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fociscope2d.errors import FociscopeError, ReaderError
from fociscope2d.io.model import ImageData

SEPARATORS = "_- ."
FIJI = re.compile(r"(C\d)-(.+)", re.IGNORECASE)
"""Fiji's "Split Channels" puts the channel in front of the name: ``C1-cell.tif``, ``C2-cell.tif``."""


@dataclass(frozen=True)
class ChannelSet:
    """The files that make up one image, in the order of the endings."""

    name: str
    files: tuple[tuple[str, Path], ...]
    """(ending, file) pairs; the ending becomes the channel name."""

    @property
    def folder(self) -> Path:
        return self.files[0][1].resolve().parent


def _stem(path: Path) -> str:
    stem = path.stem
    return stem[:-4] if stem.lower().endswith(".ome") else stem


def _split(path: Path, tags: list[str]) -> tuple[str, str] | None:
    """(image name, ending) for a file, or None when its name has none of the endings."""
    stem = _stem(path)
    fiji = FIJI.fullmatch(stem)
    if fiji and fiji[1].lower() in (t.lower() for t in tags):
        return fiji[2], next(t for t in tags if t.lower() == fiji[1].lower())
    for tag in sorted(tags, key=len, reverse=True):
        if stem.lower() == tag.lower():
            return "", tag
        cut = len(stem) - len(tag)
        if cut > 1 and stem[cut:].lower() == tag.lower() and stem[cut - 1] in SEPARATORS:
            return stem[:cut - 1], tag
    return None


def group_channel_files(paths: list[Path], tags: list[str]) -> tuple[list[ChannelSet], dict[str, str]]:
    """Group files into images.

    Returns the complete images, and for everything that could not be used a message saying why.
    """
    groups: dict[tuple[Path, str], dict[str, list[Path]]] = {}
    problems: dict[str, str] = {}
    for p in map(Path, paths):
        parts = _split(p, tags)
        if parts is None:
            problems[str(p)] = f"file name does not end in any of: {', '.join(tags)}"
            continue
        name, tag = parts
        groups.setdefault((p.parent, name.lower()), {}).setdefault(tag, []).append(p)

    sets: list[ChannelSet] = []
    for (folder, _), found in sorted(groups.items()):
        first = next(iter(found.values()))[0]
        name = _split(first, tags)[0] or folder.resolve().name  # type: ignore[index]
        missing = [t for t in tags if t not in found]
        extra = [f.name for files in found.values() if len(files) > 1 for f in files]
        if missing:
            problems[str(folder / name)] = f"no file ending in {', '.join(missing)}"
        elif extra:
            problems[str(folder / name)] = f"more than one file for the same channel: {', '.join(extra)}"
        else:
            sets.append(ChannelSet(name, tuple((t, found[t][0]) for t in tags)))
    return sets, problems


def read_channel_set(source: ChannelSet, series: int = 0, axes: str | None = None) -> ImageData:
    """Read the files of one image and stack them as channels named after the endings."""
    from fociscope2d.io import read_image

    planes, sizes, notes, readers = [], [], [], []
    for _, path in source.files:
        im = read_image(path, series=series, axes=axes)
        data = np.asarray(im.data)
        if data.shape[0] == 1:
            plane = data[0]
        elif "S" in im.source_axes.upper():  # a colour export of one channel, for example a blue DAPI picture
            plane = data[:3].max(axis=0)
            notes.append(f"{path.name}: colour picture, using the brightest of red, green and blue")
        else:
            raise ReaderError(f"{path.name}: holds {data.shape[0]} channels. With one file per channel, "
                              "each file must hold one.")
        if planes and plane.shape != planes[0].shape:
            raise ReaderError(f"{path.name}: is {plane.shape[1]} x {plane.shape[0]} pixels but "
                              f"{source.files[0][1].name} is {planes[0].shape[1]} x {planes[0].shape[0]}.")
        planes.append(plane)
        notes += [f"{path.name}: {n}" for n in im.notes]
        readers.append(im.reader)
        if im.pixel_um is not None:
            sizes.append(im.pixel_um)
    if sizes and not all(np.allclose(s, sizes[0], rtol=1e-3) for s in sizes):
        raise ReaderError(f"{source.name}: the channel files record different pixel sizes.")
    return ImageData(np.stack(planes), [t for t, _ in source.files], sizes[0] if sizes else None,
                     source.files[0][1], "CYX", readers[0], notes, name=source.name)


def find_channel_files(paths: list[Path]) -> tuple[list[str], ChannelSet | None]:
    """Work out, from the file names alone, what tells the channel files apart.

    Returns ``(labels, single)``. Usually ``labels`` are the name endings (``C1``, ``C2``) and ``single``
    is None. If the names follow no pattern but there are only two to four files, they are taken to be
    one image: ``labels`` are then the file names and ``single`` holds the files.
    """
    paths = [Path(p) for p in paths]
    groups: dict[tuple[Path, str], dict[str, tuple[str, Path]]] = {}
    for p in paths:
        stem = _stem(p)
        cut = max(stem.rfind(s) for s in SEPARATORS)
        prefix, ending = (stem[:cut], stem[cut + 1:]) if cut > 0 else ("", stem)
        if fiji := FIJI.fullmatch(stem):
            ending, prefix = fiji[1], fiji[2]
        groups.setdefault((p.parent, prefix.lower()), {}).setdefault(ending.lower(), (ending, p))
    matched = [g for g in groups.values() if len(g) >= 2]
    found: dict[str, tuple[str, Path]] = {}
    counts: dict[str, int] = {}
    for g in matched:
        for key, value in g.items():
            found.setdefault(key, value)
            counts[key] = counts.get(key, 0) + 1
    # an ending must be common to the images, and a file holding several channels is not a channel file
    endings = [found[k][0] for k in sorted(found) if counts[k] * 2 >= len(matched) and _one_channel(found[k][1])]
    if 2 <= len(endings) <= 6:
        return endings, None

    if not 2 <= len(paths) <= 4 or not all(_one_channel(p) for p in paths):
        return [], None
    labels = [_stem(p) for p in paths]
    if len({x.lower() for x in labels}) != len(labels):
        labels = [f"{p.parent.name}/{_stem(p)}" for p in paths]
    name = os.path.commonprefix([_stem(p) for p in paths]).rstrip(SEPARATORS) or paths[0].resolve().parent.name
    return labels, ChannelSet(name, tuple(zip(labels, paths, strict=True)))


def _one_channel(path: Path) -> bool:
    """True if the file holds a single channel (a colour picture of one stain counts)."""
    from fociscope2d.io import read_image

    try:
        im = read_image(path)
    except FociscopeError:
        return False
    return im.shape[0] == 1 or "S" in im.source_axes.upper()


def label_of(path: Path, labels: list[str]) -> str | None:
    """Which of the labels a file's name ends in, or None."""
    parts = _split(Path(path), labels)
    return parts[1] if parts else None
