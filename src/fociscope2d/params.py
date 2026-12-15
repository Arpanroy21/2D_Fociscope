"""Analysis parameters with defaults, units and validation.

All sizes are in microns. Every value used in a run is written to ``params.json`` next to the
results, and :func:`Params.from_json` reads that file back for an exact rerun.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fociscope2d.errors import ParameterError

COMPARTMENTS: tuple[str, ...] = ("nucleus", "cytoplasm", "cell", "outside")
"""Compartments a user can count in. ``outside`` (foci in no cell) is a quality-check count."""

ChannelSpec = int | str


@dataclass
class NucleusParams:
    """Nucleus segmentation on the DAPI channel."""

    method: str = "auto"
    """``auto`` (found from the DAPI channel) or ``manual`` (boundaries drawn by hand, read from
    ``<image>_nuclei.json`` next to the image)."""
    smooth_um: float = 1.0
    """Gaussian sigma applied before thresholding."""
    threshold: str = "local"
    """``local`` (adaptive, copes with uneven or dim DAPI) or ``otsu`` (global)."""
    local_block_um: float = 25.0
    """Block size for the ``local`` threshold."""
    split_um: float = 4.0
    """Minimum distance between nucleus centres; touching nuclei closer than this are not split."""
    split_prominence_um: float = 0.3
    """Touching nuclei are split only where the contact neck is at least this much narrower (in
    radius) than each nucleus; stops elongated nuclei being cut in two."""
    min_area_um2: float = 20.0
    """Smallest nucleus area kept."""
    drop_border: bool = True
    """Drop nuclei that touch the image edge."""


@dataclass
class CellParams:
    """Cell segmentation from the phase (or brightfield) channel."""

    method: str = "classical"
    """``classical`` (texture/edge map + nucleus-seeded watershed), ``cellpose`` (optional extra) or
    ``manual`` (boundaries drawn by hand, read from ``<image>_cells.json`` next to the image)."""
    smooth_um: float = 0.3
    """Scale of the local texture map that marks cell interiors (classical)."""
    min_area_um2: float = 50.0
    """Smaller cells are dropped."""
    cellpose_diameter_um: float | None = None
    """Typical cell diameter for Cellpose; ``None`` lets Cellpose estimate it."""
    multinucleated: str = "flag"
    """``flag``: keep cells holding several nuclei and flag them. ``split``: split them by nucleus seeds."""
    drop_border: bool = True
    """Drop cells that touch the image edge."""
    area_warn_ratio: float = 3.0
    """Warn about cells smaller than median/ratio or larger than median x ratio."""


@dataclass
class DetectionParams:
    """Foci detection, applied once over the whole field."""

    diameter_min_um: float = 0.3
    """Smallest focus, as full width at half maximum."""
    diameter_max_um: float = 0.8
    """Largest focus, as full width at half maximum."""
    background_scale: float = 3.0
    """Background removal sigma, as a multiple of the largest focus sigma."""
    candidate_threshold: float = 2.0
    """Candidate peaks must exceed this many noise units of the filtered image."""
    snr_min: float = 2.5
    """Local contrast threshold: (core mean - local background) / local noise."""
    snr_min_nucleus: float | None = None
    """Advanced: threshold for foci in nuclei (``None`` uses ``snr_min``)."""
    snr_min_cytoplasm: float | None = None
    """Advanced: threshold for foci in the cytoplasm (``None`` uses ``snr_min``)."""
    snr_min_outside: float | None = None
    """Advanced: threshold for foci outside cells/nuclei (``None`` uses ``snr_min``)."""
    min_distance_um: float = 0.5
    """Minimum distance between two foci."""
    ring_inner: float = 0.75
    """Advanced: inner radius of the background ring, as a multiple of ``diameter_max_um``."""
    ring_outer: float = 1.5
    """Advanced: outer radius of the background ring, as a multiple of ``diameter_max_um``."""
    brightness_gate: bool = False
    """Drop a dim population of detections (Otsu split of log peak intensity), e.g. faint halos around bright spots."""

    def snr_for(self, compartment: str) -> float:
        """SNR threshold for one compartment (``nucleus``, ``cytoplasm`` or ``outside``)."""
        value = getattr(self, f"snr_min_{compartment}", None)
        return self.snr_min if value is None else float(value)


@dataclass
class OutputParams:
    """What to write besides the tables."""

    label_images: bool = True
    """Write nucleus and cell label images (TIFF) for checking in Fiji."""


@dataclass
class PerformanceParams:
    """Speed and memory."""

    tile_px: int = 1024
    """Detection runs in tiles of this size (with overlap); results do not depend on it."""


@dataclass
class Params:
    """All parameters of a fociscope2d run.

    Channels are given by index or by name. ``count_in`` is required when a phase channel is set;
    without a phase channel only ``nucleus`` counting is possible.
    """

    dapi: ChannelSpec | None = None
    foci: list[ChannelSpec] = field(default_factory=list)
    phase: ChannelSpec | None = None
    count_in: tuple[str, ...] | None = None
    channel_files: list[str] = field(default_factory=list)
    """Only when each channel is its own file: the endings of the file names, for example
    ``["DAPI", "DsRed"]``. They become the channel names."""
    pixel_size_um: tuple[float, float] | None = None
    """(y, x) override; ``None`` reads it from the file metadata."""
    axes: str | None = None
    """Axis order override for files without metadata, e.g. ``CYX``."""
    series: int = 0
    """Image/scene/position index inside multi-image files."""
    nucleus: NucleusParams = field(default_factory=NucleusParams)
    cells: CellParams = field(default_factory=CellParams)
    detection: DetectionParams = field(default_factory=DetectionParams)
    output: OutputParams = field(default_factory=OutputParams)
    performance: PerformanceParams = field(default_factory=PerformanceParams)

    def __post_init__(self) -> None:
        if isinstance(self.foci, (int, str)):
            self.foci = [self.foci]
        self.foci = [_channel_spec(c) for c in self.foci]
        if isinstance(self.channel_files, str):
            self.channel_files = self.channel_files.split(",")
        self.channel_files = [str(t).strip() for t in self.channel_files or [] if str(t).strip()]
        if self.dapi is not None:
            self.dapi = _channel_spec(self.dapi)
        if self.phase is not None:
            self.phase = _channel_spec(self.phase)
        if self.count_in is not None:
            self.count_in = parse_count_in(self.count_in)
        if self.pixel_size_um is not None:
            vs = tuple(float(v) for v in self.pixel_size_um)
            if len(vs) != 2 or min(vs) <= 0:
                raise ParameterError(f"pixel_size_um must be two positive numbers (y, x), got {vs}")
            self.pixel_size_um = vs  # type: ignore[assignment]

    # ------------------------------------------------------------------ validation
    def validate(self) -> None:
        """Check the whole parameter set before a run; raise :class:`ParameterError` if invalid.

        This is where the compartment choice is enforced: with a phase channel, ``count_in`` must be
        given explicitly; nothing is chosen silently.
        """
        if self.dapi is None:
            raise ParameterError("No DAPI channel given: set dapi (CLI: --dapi INDEX_OR_NAME).")
        if not self.foci:
            raise ParameterError("No foci channel given: set foci (CLI: --foci INDEX_OR_NAME, repeatable).")
        if len(self.channel_files) == 1:
            raise ParameterError("channel_files needs at least two endings, one for DAPI and one for foci.")
        if len({t.lower() for t in self.channel_files}) != len(self.channel_files):
            raise ParameterError("The same ending is given twice in channel_files.")
        used = [self.dapi, *self.foci] + ([self.phase] if self.phase is not None else [])
        if len({str(c) for c in used}) != len(used):
            raise ParameterError(f"The same channel is assigned twice: dapi={self.dapi}, foci={self.foci}, "
                                 f"phase={self.phase}.")
        if self.phase is None:
            if self.count_in is None:
                self.count_in = ("nucleus",)
            extra = [c for c in self.count_in if c != "nucleus"]
            if extra:
                raise ParameterError(
                    f"Counting in {', '.join(extra)} needs cell outlines from a phase channel "
                    "(CLI: --phase INDEX_OR_NAME). Without phase, only 'nucleus' counting is available.")
        elif not self.count_in:
            raise ParameterError(
                "count_in is required when a phase channel is set (CLI: --count-in; choose from "
                "nucleus, cytoplasm, cell, all, outside). fociscope2d does not pick compartments for you.")
        _choice("nucleus.method", self.nucleus.method, ("auto", "manual"))
        _choice("nucleus.threshold", self.nucleus.threshold, ("otsu", "local"))
        _choice("cells.method", self.cells.method, ("classical", "cellpose", "manual"))
        _choice("cells.multinucleated", self.cells.multinucleated, ("flag", "split"))
        d = self.detection
        if not 0 < d.diameter_min_um <= d.diameter_max_um:
            raise ParameterError("detection.diameter_min_um must be > 0 and <= detection.diameter_max_um "
                                 f"(got {d.diameter_min_um}, {d.diameter_max_um}).")
        if not d.ring_inner < d.ring_outer:
            raise ParameterError("detection.ring_inner must be smaller than detection.ring_outer.")
        for name in ("background_scale", "min_distance_um"):
            if getattr(d, name) <= 0:
                raise ParameterError(f"detection.{name} must be positive.")
    # ------------------------------------------------------------------ (de)serialisation
    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form (JSON-ready)."""
        out = dataclasses.asdict(self)
        out["count_in"] = list(self.count_in) if self.count_in is not None else None
        out["pixel_size_um"] = list(self.pixel_size_um) if self.pixel_size_um is not None else None
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Params:
        """Build from :meth:`to_dict` output. Unknown keys raise :class:`ParameterError`."""
        data = dict(data)
        sections = {"nucleus": NucleusParams, "cells": CellParams, "detection": DetectionParams,
                    "output": OutputParams, "performance": PerformanceParams}
        kwargs: dict[str, Any] = {}
        top = {f.name for f in dataclasses.fields(cls)}
        for key, value in data.items():
            if key not in top:
                raise ParameterError(f"Unknown parameter '{key}'.")
            if key in sections:
                sub = sections[key]
                names = {f.name for f in dataclasses.fields(sub)}
                bad = set(value) - names
                if bad:
                    raise ParameterError(f"Unknown parameter(s) in '{key}': {', '.join(sorted(bad))}.")
                value = dict(value)
                kwargs[key] = sub(**value)
            else:
                kwargs[key] = value
        if kwargs.get("count_in") is not None:
            kwargs["count_in"] = tuple(kwargs["count_in"])
        if kwargs.get("pixel_size_um") is not None:
            kwargs["pixel_size_um"] = tuple(kwargs["pixel_size_um"])
        return cls(**kwargs)

    def to_json(self, path: str | Path | None = None, **extra: Any) -> str:
        """Serialise to JSON; ``extra`` keys (versions, per-image info) are stored under ``run``."""
        payload: dict[str, Any] = {"params": self.to_dict()}
        if extra:
            payload["run"] = extra
        text = json.dumps(payload, indent=2, default=_json_default)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, path_or_text: str | Path) -> Params:
        """Read parameters from a ``params.json`` file (or its text)."""
        p = Path(path_or_text) if not str(path_or_text).lstrip().startswith("{") else None
        text = p.read_text(encoding="utf-8") if p is not None else str(path_or_text)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ParameterError(f"Cannot parse parameter file: {exc}") from exc
        return cls.from_dict(payload.get("params", payload))

    def set_value(self, dotted: str, raw: str) -> None:
        """Set one parameter from text, e.g. ``set_value("detection.snr_min", "3")``.

        The text is converted to the type of the current value (bool, int, float, tuple, None).
        """
        parts = dotted.split(".")
        obj: Any = self
        for part in parts[:-1]:
            if not hasattr(obj, part) or not dataclasses.is_dataclass(getattr(obj, part)):
                raise ParameterError(f"Unknown parameter section '{part}' in '{dotted}'.")
            obj = getattr(obj, part)
        name = parts[-1]
        if not dataclasses.is_dataclass(obj) or name not in {f.name for f in dataclasses.fields(obj)}:
            raise ParameterError(f"Unknown parameter '{dotted}'.")
        setattr(obj, name, _coerce(raw, getattr(obj, name), dotted))
        self.__post_init__()


def parse_count_in(value: str | Iterable[str]) -> tuple[str, ...]:
    """Normalise a compartment choice. ``all`` means nucleus, cytoplasm and cell.

    >>> parse_count_in("cell,nucleus")
    ('nucleus', 'cell')
    """
    items = value.split(",") if isinstance(value, str) else list(value)
    chosen: set[str] = set()
    for item in items:
        name = str(item).strip().lower()
        if not name:
            continue
        if name == "all":
            chosen |= {"nucleus", "cytoplasm", "cell"}
        elif name in COMPARTMENTS:
            chosen.add(name)
        else:
            raise ParameterError(f"Unknown compartment '{item}'. "
                                 "Choose from nucleus, cytoplasm, cell, all, outside.")
    return tuple(c for c in COMPARTMENTS if c in chosen)


def _channel_spec(value: Any) -> ChannelSpec:
    if isinstance(value, bool):
        raise ParameterError(f"Invalid channel {value!r}")
    if isinstance(value, int):
        return value
    text = str(value).strip()
    return int(text) if text.lstrip("-").isdigit() else text


def _choice(name: str, value: Any, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ParameterError(f"{name} must be one of {', '.join(allowed)}; got {value!r}.")


def _coerce(raw: str, current: Any, name: str) -> Any:
    text = raw.strip()
    if text.lower() in ("none", "null", ""):
        return None
    try:
        if isinstance(current, bool):
            if text.lower() in ("1", "true", "yes", "on"):
                return True
            if text.lower() in ("0", "false", "no", "off"):
                return False
            raise ValueError(text)
        if isinstance(current, tuple):
            return tuple(s.strip() for s in text.split(",") if s.strip())
        if isinstance(current, int) and not isinstance(current, bool):
            return int(text)
        if isinstance(current, float) or current is None:
            try:
                return int(text) if current is None and text.isdigit() else float(text)
            except ValueError:
                if current is None:
                    return text
                raise
    except ValueError as exc:
        raise ParameterError(f"Cannot use '{raw}' for {name} (expected {type(current).__name__}).") from exc
    return text


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)
