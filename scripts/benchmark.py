"""Accuracy of fociscope2d on synthetic images with known ground truth.

Runs the full pipeline (nuclei, classical cells, detection, assignment) over a range of focus SNR
values and seeds, and writes:

    <out>/benchmark_runs.csv     one row per (snr, seed)
    <out>/benchmark_table.md     mean over seeds, the table used in the README
    <out>/benchmark.png          precision, recall and count error against SNR

plus a check for false positives in images without foci.

Usage:  python scripts/benchmark.py [--out docs/benchmark] [--seeds 3] [--snr 2 3 4 6 8 12] [--snr-min 2.5]

The generator and the detector were written by the same people, so these numbers are a best case.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import fociscope2d
from fociscope2d import Params, analyze_image
from fociscope2d.evaluate import match_foci
from fociscope2d.io.model import ImageData
from fociscope2d.synthetic import make_synthetic

YX = ["y_um", "x_um"]
COMPS = ("nucleus", "cytoplasm", "cell")


def as_image(s) -> ImageData:
    return ImageData(s.image, list(s.channel_names), s.pixel_um, None, "CYX", "synthetic")


SNR_MIN: float | None = None  # --snr-min; None keeps the default detection.snr_min


def params(**kw) -> Params:
    p = Params(dapi="DAPI", foci=["FOCI"], **kw)
    if SNR_MIN is not None:
        p.detection.snr_min = SNR_MIN
    return p


def run_one(snr: float, seed: int) -> dict:
    s = make_synthetic(seed, snr=snr)
    t0 = time.perf_counter()
    r = analyze_image(as_image(s), params(phase="PHASE", count_in="all"))
    secs = time.perf_counter() - t0
    m = match_foci(r.foci[YX].to_numpy(), s.foci[YX].to_numpy())
    pred_comp = r.foci.compartment.to_numpy()
    true_comp = s.foci.compartment.to_numpy()
    row = {"snr": snr, "seed": seed, "n_true": m.n_true, "n_pred": m.n_pred, "precision": m.precision,
           "recall": m.recall, "f1": m.f1, "double_counts": m.double_counts,
           "compartment_agreement": float(np.mean(pred_comp[m.pairs[:, 0]] == true_comp[m.pairs[:, 1]]))
           if len(m.pairs) else float("nan"), "seconds": secs}
    for comp in ("nucleus", "cytoplasm"):
        sel = true_comp == comp
        row[f"recall_{comp}"] = float(m.true_matched[sel].mean()) if sel.any() else float("nan")
    truth = s.counts()
    for comp in COMPS:
        pred = int(r.cells[f"foci_foci_{comp}"].sum())
        true = int(truth[comp].sum())
        row[f"count_error_{comp}"] = (pred - true) / true if true else float("nan")
    return row


def empty_false_positives(seeds: int) -> list[int]:
    out = []
    for seed in range(seeds):
        s = make_synthetic(seed, focus_scale=0.0)
        r = analyze_image(as_image(s), params())
        out.append(len(r.foci))
    return out


def table(runs: pd.DataFrame) -> str:
    g = runs.groupby("snr").mean(numeric_only=True)
    lines = ["| SNR | precision | recall | recall nucleus | recall cytoplasm | compartment agreement "
             "| count error nucleus | count error cytoplasm | count error cell |",
             "|---|---|---|---|---|---|---|---|---|"]
    for snr, r in g.iterrows():
        lines.append(f"| {snr:g} | {r.precision:.2f} | {r.recall:.2f} | {r.recall_nucleus:.2f} | "
                     f"{r.recall_cytoplasm:.2f} | {r.compartment_agreement:.2f} | {r.count_error_nucleus:+.0%} | "
                     f"{r.count_error_cytoplasm:+.0%} | {r.count_error_cell:+.0%} |")
    return "\n".join(lines) + "\n"


def figure(runs: pd.DataFrame, path: Path) -> None:
    from matplotlib.figure import Figure

    g = runs.groupby("snr")
    mean, lo, hi = g.mean(numeric_only=True), g.min(numeric_only=True), g.max(numeric_only=True)
    fig = Figure(figsize=(9, 3.6), dpi=110, layout="constrained")
    a, b = fig.subplots(1, 2)
    for name, colour in (("precision", "#0072B2"), ("recall_nucleus", "#E69F00"), ("recall_cytoplasm", "#009E73")):
        a.plot(mean.index, mean[name], "o-", color=colour, label=name.replace("_", " "))
        a.fill_between(mean.index, lo[name], hi[name], color=colour, alpha=0.2, lw=0)
    a.set(xlabel="focus SNR", ylabel="fraction", ylim=(0, 1.02), title="Detection (range over seeds shaded)")
    a.legend(loc="lower right", fontsize=8)
    for comp, colour in zip(COMPS, ("#E69F00", "#009E73", "#56B4E9"), strict=True):
        col = f"count_error_{comp}"
        b.plot(mean.index, 100 * mean[col], "o-", color=colour, label=comp)
        b.fill_between(mean.index, 100 * lo[col], 100 * hi[col], color=colour, alpha=0.2, lw=0)
    b.axhline(0, color="grey", lw=0.8)
    b.set(xlabel="focus SNR", ylabel="count error (%)", title="Total count per compartment vs truth")
    b.legend(loc="lower right", fontsize=8)
    fig.savefig(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("docs/benchmark"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--snr", type=float, nargs="+", default=[2, 3, 4, 6, 8, 12])
    ap.add_argument("--snr-min", type=float, default=None, help="detection.snr_min (default: the package default)")
    args = ap.parse_args()
    global SNR_MIN
    SNR_MIN = args.snr_min
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for snr in args.snr:
        for seed in range(args.seeds):
            rows.append(run_one(snr, seed))
            print(f"snr {snr:g} seed {seed}: P {rows[-1]['precision']:.3f} R {rows[-1]['recall']:.3f}", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(args.out / "benchmark_runs.csv", index=False)
    fp = empty_false_positives(args.seeds)
    setting = "default parameters" if SNR_MIN is None else f"detection.snr_min = {SNR_MIN:g}"
    text = (f"fociscope2d {fociscope2d.__version__}, {args.seeds} seeds per SNR, {setting}, classical cells, "
            f"pixel 0.13 um, mean of {len(runs)} runs.\n\n" + table(runs)
            + f"\nImages without foci: {sum(fp)} false detections in {args.seeds} images.\n"
            + f"Mean run time per image: {runs.seconds.mean():.1f} s.\n")
    (args.out / "benchmark_table.md").write_text(text, encoding="utf-8")
    figure(runs, args.out / "benchmark.png")
    print(text)


if __name__ == "__main__":
    main()
