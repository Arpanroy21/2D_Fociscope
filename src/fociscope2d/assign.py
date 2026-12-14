"""Compartment map, focus assignment and the count tables.

Every focus gets exactly one compartment from the pixel under its centre: nucleus, cytoplasm (cell
outline minus the nucleus) or outside.
Hence nucleus + cytoplasm = cell for every cell, by construction. Foci are never deleted: those that
do not count carry an ``excluded_reason``.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from fociscope2d.detect import COMP_CYTOPLASM, COMP_NUCLEUS, COMP_OUTSIDE
from fociscope2d.params import Params
from fociscope2d.segment.cells import CellsResult
from fociscope2d.segment.nuclei import NucleiResult

COMP_NAMES = {COMP_OUTSIDE: "outside", COMP_NUCLEUS: "nucleus", COMP_CYTOPLASM: "cytoplasm"}

FOCI_TABLE_COLUMNS = [
    "image", "channel", "focus_id", "cell_id", "nucleus_id", "compartment", "counted", "excluded_reason",
    "x_um", "y_um", "x_px", "y_px", "area_um2", "peak_intensity", "mean_intensity", "local_background",
    "local_snr"]
"""Columns of foci_table.csv. ``excluded_reason`` is one of :data:`EXCLUDED_REASONS` or empty."""

EXCLUDED_REASONS = ("gated", "outside", "edge_nucleus", "edge_cell", "no_cell", "not_selected")

CELL_BASE_COLUMNS = [
    "image", "cell_id", "nucleus_id", "n_nuclei", "multinucleated", "no_cell", "touches_edge", "area_outlier",
    "nucleus_area_um2", "cell_area_um2", "cytoplasm_area_um2", "count_in"]
NUCLEUS_BASE_COLUMNS = ["image", "nucleus_id", "touches_edge", "nucleus_area_um2", "count_in"]
PER_CELL = ("nucleus", "cytoplasm", "cell")


def channel_label(name: str | None, index: int) -> str:
    """File- and column-safe channel name (``c<index>`` when the name is empty)."""
    text = re.sub(r"[^0-9A-Za-z]+", "_", name or "").strip("_").lower()
    return text or f"c{index}"


def compartment_map(nuclei_labels: np.ndarray, cell_labels: np.ndarray | None) -> np.ndarray:
    """(Y, X) uint8 map: 1 nucleus, 2 cytoplasm, 0 outside."""
    comp = np.zeros(nuclei_labels.shape, np.uint8)
    if cell_labels is not None:
        comp[cell_labels > 0] = COMP_CYTOPLASM
    comp[nuclei_labels > 0] = COMP_NUCLEUS
    return comp


def excluded_objects(nuclei: NucleiResult, cells: CellsResult | None, params: Params) -> tuple[set[int], set[int]]:
    """Nuclei and cells excluded by the border rules: (nucleus ids, cell ids).

    A cell is also dropped when one of its nuclei is dropped, so a cell never loses part of its count.
    """
    if cells is not None and cells.method == "manual":
        # only hand-drawn cells are counted, including those at the image edge
        return set(cells.nucleus_cell.nucleus_id[cells.nucleus_cell.no_cell].astype(int)), set()
    nuc_edge = set(nuclei.table.nucleus_id[nuclei.table.touches_edge].astype(int)) \
        if params.nucleus.drop_border else set()
    cell_drop: set[int] = set()
    if cells is not None:
        if params.cells.drop_border:
            cell_drop |= set(cells.table.cell_id[cells.table.touches_edge].astype(int))
        owner = cells.nucleus_cell.set_index("nucleus_id").cell_id
        cell_drop |= {int(owner[n]) for n in nuc_edge if n in owner.index and owner[n]}
    return nuc_edge, cell_drop


def assign_foci(det: pd.DataFrame, image: str, channel: str, comp: np.ndarray, nuclei: NucleiResult,
                cells: CellsResult | None, params: Params) -> pd.DataFrame:
    """Turn a detection table into foci_table rows (compartment, cell, nucleus, counted, reason)."""
    n = len(det)
    if n == 0:
        return pd.DataFrame(columns=FOCI_TABLE_COLUMNS)
    shape = np.array(comp.shape) - 1
    idx = np.clip(np.rint(det[["y_px", "x_px"]].to_numpy()).astype(int), 0, shape)
    y, x = idx.T
    code = comp[y, x]
    nuc_id = nuclei.labels[y, x].astype(int)
    if cells is not None:
        owner = dict(zip(cells.nucleus_cell.nucleus_id.astype(int), cells.nucleus_cell.cell_id.astype(int),
                         strict=True))
        pix_cell = cells.labels[y, x].astype(int)
        cell_id = np.where(code == COMP_NUCLEUS, [owner.get(int(i), 0) for i in nuc_id], pix_cell)
        cell_id = np.where(code == COMP_OUTSIDE, 0, cell_id)
    else:
        cell_id = np.zeros(n, int)

    chosen = set(params.count_in or ("nucleus",))
    nuc_drop, cell_drop = excluded_objects(nuclei, cells, params)
    reason = np.full(n, "", dtype=object)
    gated = det["gated"].to_numpy(bool) if "gated" in det else np.zeros(n, bool)
    for i in range(n):
        c = int(code[i])
        if gated[i]:
            reason[i] = "gated"
        elif c == COMP_OUTSIDE:
            reason[i] = "" if "outside" in chosen else "outside"
        elif nuc_id[i] in nuc_drop:
            reason[i] = "no_cell" if cells is not None and cells.method == "manual" else "edge_nucleus"
        elif cell_id[i] in cell_drop:
            reason[i] = "edge_cell"
        elif c == COMP_NUCLEUS:
            if cells is not None and cell_id[i] == 0 and "nucleus" not in chosen:
                reason[i] = "no_cell"
            elif not chosen & {"nucleus", "cell"}:
                reason[i] = "not_selected"
        elif c == COMP_CYTOPLASM and not chosen & {"cytoplasm", "cell"}:
            reason[i] = "not_selected"

    out = pd.DataFrame({
        "image": image, "channel": channel, "focus_id": det["focus_id"].to_numpy(),
        "cell_id": np.where(cell_id > 0, cell_id, 0), "nucleus_id": np.where(code == COMP_NUCLEUS, nuc_id, 0),
        "compartment": [COMP_NAMES[int(c)] for c in code], "counted": reason == "", "excluded_reason": reason,
    })
    for col in FOCI_TABLE_COLUMNS[8:]:
        out[col] = det[col].to_numpy()
    return out[FOCI_TABLE_COLUMNS]


def count_table(image: str, foci: pd.DataFrame, channels: list[str], nuclei: NucleiResult,
                cells: CellsResult | None, params: Params, pixel_um: float) -> pd.DataFrame:
    """cells_counts (with phase) or nuclei_counts (without) for one image, all foci channels."""
    chosen = [c for c in PER_CELL if c in (params.count_in or ("nucleus",))]
    count_in = ";".join(params.count_in or ("nucleus",))
    nt = nuclei.table.set_index("nucleus_id")
    nuc_drop, cell_drop = excluded_objects(nuclei, cells, params)
    counted = foci[foci["counted"].astype(bool)]

    if cells is None:
        keep = [int(i) for i in nt.index if int(i) not in nuc_drop]
        rows = pd.DataFrame({
            "image": image, "nucleus_id": keep, "touches_edge": nt.touches_edge.reindex(keep).to_numpy(bool),
            "nucleus_area_um2": nt.area_um2.reindex(keep).to_numpy(),
            "count_in": count_in},
            columns=NUCLEUS_BASE_COLUMNS)
        for ch in channels:
            f = counted[(counted.channel == ch) & (counted.compartment == "nucleus")]
            rows[f"foci_{ch}_nucleus"] = rows.nucleus_id.map(f.nucleus_id.value_counts()).fillna(0).astype(int)
        return rows

    ct = cells.table.set_index("cell_id")
    foot = nuclei.labels
    records = []
    for cid in ct.index:
        cid = int(cid)
        if cid in cell_drop:
            continue
        ids = [int(s) for s in ct.nucleus_ids[cid].split(";") if s]
        sub = nt.reindex(ids)
        cell_px = cells.labels == cid
        nuc_px = int((cell_px & np.isin(foot, ids)).sum())
        records.append({
            "image": image, "cell_id": cid, "nucleus_id": ";".join(map(str, ids)), "n_nuclei": len(ids),
            "multinucleated": bool(ct.multinucleated[cid]), "no_cell": False,
            "touches_edge": bool(ct.touches_edge[cid]), "area_outlier": bool(ct.area_outlier[cid]),
            "nucleus_area_um2": float(sub.area_um2.sum()),
            "cell_area_um2": float(ct.area_um2[cid]),
            "cytoplasm_area_um2": float(ct.area_um2[cid]) - nuc_px * pixel_um ** 2, "count_in": count_in})
    for _, r in cells.nucleus_cell[cells.nucleus_cell.no_cell].iterrows():
        nid = int(r.nucleus_id)
        if nid in nuc_drop:
            continue
        records.append({
            "image": image, "cell_id": pd.NA, "nucleus_id": str(nid), "n_nuclei": 1, "multinucleated": False,
            "no_cell": True, "touches_edge": bool(nt.touches_edge[nid]), "area_outlier": False,
            "nucleus_area_um2": float(nt.area_um2[nid]),
            "cell_area_um2": np.nan, "cytoplasm_area_um2": np.nan, "count_in": count_in})
    rows = pd.DataFrame(records, columns=CELL_BASE_COLUMNS)
    rows["cell_id"] = rows["cell_id"].astype("Int64")
    for ch in channels:
        fc = counted[counted.channel == ch]
        by_cell = {c: fc[(fc.compartment == c) & (fc.cell_id > 0)].cell_id.value_counts() for c in
                   ("nucleus", "cytoplasm")}
        by_nuc = fc[fc.compartment == "nucleus"].nucleus_id.value_counts()
        nuc_counts = rows.cell_id.map(by_cell["nucleus"]).astype("Float64").fillna(0)
        # rows without a cell: their nuclear count comes from the nucleus itself
        alone = rows.no_cell.to_numpy(bool)
        nuc_counts[alone] = [float(by_nuc.get(int(n), 0)) for n in rows.nucleus_id[alone]]
        cyto_counts = rows.cell_id.map(by_cell["cytoplasm"]).astype("Float64").fillna(0)
        cyto_counts[alone] = pd.NA
        values = {"nucleus": nuc_counts, "cytoplasm": cyto_counts,
                  "cell": (nuc_counts + cyto_counts).where(~pd.Series(alone, index=rows.index), pd.NA)}
        for comp in chosen:
            rows[f"foci_{ch}_{comp}"] = values[comp].astype("Int64")
    return rows


def summary_rows(image: str, foci: pd.DataFrame, counts: pd.DataFrame, channels: list[str],
                 nuclei: NucleiResult, cells: CellsResult | None, params: Params, n_warnings: int) -> pd.DataFrame:
    """summary.csv rows for one image (one per foci channel)."""
    chosen = list(params.count_in or ("nucleus",))
    nuc_drop, cell_drop = excluded_objects(nuclei, cells, params)
    rows = []
    for ch in channels:
        f = foci[foci.channel == ch]
        r: dict = {
            "image": image, "channel": ch,
            "n_nuclei": int(len(nuclei.table) - len(nuc_drop)),
            "n_cells": int((~counts.no_cell).sum()) if cells is not None else np.nan,
            "n_dropped_edge": len(cell_drop) if cells is not None else len(nuc_drop),
            "n_multinucleated": int(counts.multinucleated.sum()) if cells is not None else np.nan,
            "count_in": ";".join(chosen),
        }
        for comp in chosen:
            if comp == "outside":
                r["total_outside"] = int(((f.compartment == "outside") & f.counted).sum())
                continue
            col = counts[f"foci_{ch}_{comp}"].astype("Float64")
            r[f"total_{comp}"] = int(col.sum())
            r[f"mean_{comp}_per_cell"] = float(col.mean()) if col.notna().any() else np.nan
            r[f"median_{comp}_per_cell"] = float(col.median()) if col.notna().any() else np.nan
        r["foci_outside_cells"] = int((f.compartment == "outside").sum()) if cells is not None else np.nan
        r["foci_unassigned"] = int((~f["counted"].astype(bool)).sum())
        r["drop_border_nuclei"] = params.nucleus.drop_border
        r["drop_border_cells"] = params.cells.drop_border if cells is not None else np.nan
        r["n_warnings"] = n_warnings
        rows.append(r)
    return pd.DataFrame(rows)
