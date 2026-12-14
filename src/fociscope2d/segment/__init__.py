"""Segmentation of nuclei (DAPI) and cells (phase)."""

from fociscope2d.segment.cells import CellsResult, segment_cells
from fociscope2d.segment.nuclei import NucleiResult, segment_nuclei

__all__ = ["CellsResult", "NucleiResult", "segment_cells", "segment_nuclei"]
