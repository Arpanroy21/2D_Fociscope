"""Shared fixtures. Synthetic images are cached per session because generating them takes ~1 s."""

import functools

import pytest

from fociscope2d.synthetic import make_synthetic

# A slightly coarser pixel than the default keeps CI fast while foci still span ~2 px.
FAST_PIXEL = (0.15, 0.15)


@functools.lru_cache(maxsize=16)
def synth(seed: int = 0, **kw):
    kw.setdefault("pixel_um", FAST_PIXEL)
    return make_synthetic(seed, **kw)


@pytest.fixture(scope="session")
def syn():
    """Default synthetic image (SNR 8, with phase)."""
    return synth(0)


def as_image(s, x_stop=None):
    """Wrap a SyntheticData as an ImageData (optionally cropped in x) without writing a file."""
    from fociscope2d.io.model import ImageData

    data = s.image if x_stop is None else s.image[..., :x_stop]
    return ImageData(data, list(s.channel_names), s.pixel_um, None, "CYX", "synthetic")
