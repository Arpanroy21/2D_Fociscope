"""Small label-image helpers shared by the segmenters."""

from __future__ import annotations

import numpy as np
from skimage.segmentation import relabel_sequential


def edge_labels(labels: np.ndarray) -> set[int]:
    """Labels touching the x/y border (last two axes) of a label image."""
    parts = [labels[..., 0, :], labels[..., -1, :], labels[..., :, 0], labels[..., :, -1]]
    ids = set(np.unique(np.concatenate([p.ravel() for p in parts])).tolist())
    ids.discard(0)
    return ids


def remove_labels(labels: np.ndarray, ids: set[int] | list[int]) -> np.ndarray:
    """Set the given label ids to 0 (returns a new array)."""
    if not ids:
        return labels.copy()
    out = labels.copy()
    out[np.isin(out, list(ids))] = 0
    return out


def drop_small(labels: np.ndarray, min_pixels: float) -> np.ndarray:
    """Remove labels with fewer than ``min_pixels`` pixels."""
    counts = np.bincount(labels.ravel())
    small = np.flatnonzero(counts < min_pixels)
    small = small[small > 0]
    return remove_labels(labels, set(small.tolist()))


def relabel(labels: np.ndarray) -> np.ndarray:
    """Make label ids consecutive (1..n), keeping their order."""
    return relabel_sequential(labels)[0].astype(np.int32)


def odd(n: float) -> int:
    """Nearest odd integer >= 3 (block sizes of local thresholds)."""
    k = max(3, int(round(n)))
    return k if k % 2 else k + 1
