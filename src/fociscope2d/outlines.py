"""Cell boundaries drawn by hand: saved next to the image as ``<image>_cells.json``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from skimage.draw import polygon

from fociscope2d.errors import ParameterError

Outline = list[tuple[float, float]]
"""One cell boundary: (x, y) points in image pixels."""


def outline_path(folder: str | Path, name: str) -> Path:
    """Where the boundaries of the image ``name`` in ``folder`` are kept."""
    if name.lower().endswith(".ome"):
        name = name[:-4]
    return Path(folder) / f"{name}_cells.json"


def save_outlines(path: str | Path, outlines: list[Outline], shape: tuple[int, int]) -> None:
    data = {"height": int(shape[0]), "width": int(shape[1]),
            "cells": [[[round(float(x), 1), round(float(y), 1)] for x, y in o] for o in outlines]}
    Path(path).write_text(json.dumps(data), encoding="utf-8")


def load_outlines(path: str | Path, shape: tuple[int, int]) -> list[Outline]:
    """Read boundaries, refusing a file that was drawn on an image of another size."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cells = [[(float(x), float(y)) for x, y in o] for o in data["cells"]]
        size = (int(data["height"]), int(data["width"]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ParameterError(f"Cannot read the cell boundaries in {path}: {exc}") from exc
    if size != tuple(shape):
        raise ParameterError(f"{Path(path).name} was drawn on a {size[1]} x {size[0]} image, but this image is "
                             f"{shape[1]} x {shape[0]}. Draw the boundaries again.")
    return cells


def labels_from_outlines(outlines: list[Outline], shape: tuple[int, int]) -> np.ndarray:
    """(Y, X) int32 image with cell 1, 2, ... filled in. Where two cells overlap, the first drawn keeps it."""
    labels = np.zeros(shape, np.int32)
    for i, points in enumerate(outlines, 1):
        if len(points) < 3:
            continue
        x, y = np.array(points, float).T
        rr, cc = polygon(y, x, shape=shape)
        free = labels[rr, cc] == 0
        labels[rr[free], cc[free]] = i
    return labels
