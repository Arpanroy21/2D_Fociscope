"""fociscope2d: count foci in fluorescence images per nucleus and per cell compartment."""

from __future__ import annotations

import logging

from fociscope2d.errors import FociscopeError
from fociscope2d.io import read_metadata
from fociscope2d.params import Params

__version__ = "0.1.0"

logging.getLogger(__name__).addHandler(logging.NullHandler())


def __getattr__(name: str):
    # the pipeline pulls in scikit-image and pandas; import it on first use so `fociscope2d info` stays fast
    if name in ("analyze_image", "analyze_batch", "ImageResult", "BatchResult"):
        from fociscope2d import pipeline

        return getattr(pipeline, name)
    if name == "write_outputs":
        from fociscope2d.outputs import write_outputs

        return write_outputs
    raise AttributeError(f"module 'fociscope2d' has no attribute {name!r}")


__all__ = ["BatchResult", "FociscopeError", "ImageResult", "Params", "__version__", "analyze_batch",
           "analyze_image", "read_metadata", "write_outputs"]
