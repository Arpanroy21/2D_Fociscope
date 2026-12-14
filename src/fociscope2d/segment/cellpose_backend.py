"""Optional Cellpose backend for cell segmentation (``pip install 'fociscope2d[cellpose]'``).

Runs the Cellpose-SAM model (``cpsam``) on the phase image with the DAPI image as a second channel.
Cellpose finds cells without the nucleus seeds, so cells holding several nuclei can be flagged or
split by the matching step. The model weights (about 1.2 GB) are downloaded on first use.
"""

from __future__ import annotations

import logging

import numpy as np

from fociscope2d.errors import MissingExtraError
from fociscope2d.params import CellParams

log = logging.getLogger(__name__)

_TARGET_PX_UM = 0.3
"""Images are downsampled to about this pixel size before Cellpose (speed; cells stay ~30-100 px wide)."""

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        try:
            from cellpose import models
        except ImportError as e:
            raise MissingExtraError("cell method 'cellpose' needs the optional extra: "
                                    "pip install 'fociscope2d[cellpose]'") from e
        log.info("loading the Cellpose-SAM model (downloads about 1.2 GB on first use)")
        _MODEL = models.CellposeModel(gpu=True)
    return _MODEL


def cellpose_cells(plane: np.ndarray, nuc: np.ndarray, px: float, p: CellParams,
                   dapi: np.ndarray | None = None) -> np.ndarray:
    """Cell labels (Y, X) from Cellpose on the phase image (plus the DAPI image when given)."""
    model = _model()
    k = max(1, int(round(_TARGET_PX_UM / px)))
    img = _down(plane, k)
    if dapi is not None:
        img = np.stack([img, _down(np.asarray(dapi, np.float32), k)], axis=-1)
    diameter = None if p.cellpose_diameter_um is None else p.cellpose_diameter_um / (px * k)
    masks, *_ = model.eval(img, diameter=diameter, channel_axis=-1 if img.ndim == 3 else None)
    masks = np.asarray(masks, dtype=np.int32)
    if k > 1:
        masks = np.repeat(np.repeat(masks, k, axis=0), k, axis=1)
        masks = np.pad(masks, ((0, max(0, nuc.shape[0] - masks.shape[0])),
                               (0, max(0, nuc.shape[1] - masks.shape[1]))), mode="edge")
        masks = masks[:nuc.shape[0], :nuc.shape[1]]
    log.info("cellpose: %d cells (downsampled x%d)", int(masks.max()), k)
    return masks


def _down(img: np.ndarray, k: int) -> np.ndarray:
    """Block-average by ``k`` (crops the remainder)."""
    if k == 1:
        return np.asarray(img, np.float32)
    ny, nx = (img.shape[0] // k) * k, (img.shape[1] // k) * k
    return img[:ny, :nx].reshape(ny // k, k, nx // k, k).mean(axis=(1, 3)).astype(np.float32)
