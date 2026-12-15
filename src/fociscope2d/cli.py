"""Command line: ``fociscope2d info``, ``fociscope2d run`` and ``fociscope2d gui``.

The CLI only builds a :class:`~fociscope2d.params.Params` and calls the public API. Exit codes: 0 success,
1 some images failed (the others were written), 2 invalid arguments or parameters.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from fociscope2d import __version__
from fociscope2d.errors import FociscopeError, MissingExtraError, ParameterError
from fociscope2d.params import COMPARTMENTS, Params, parse_count_in

log = logging.getLogger("fociscope2d")

COUNT_IN_REQUIRED = ("--count-in is required when --phase is set "
                     "(choose from nucleus, cytoplasm, cell, all, outside)")
_CHOICES = ["nucleus", "cytoplasm", "cell", "all", "outside"]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fociscope2d", description="Count foci in fluorescence images per nucleus "
                                 "and per cell compartment.")
    ap.add_argument("--version", action="version", version=f"fociscope2d {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    info = sub.add_parser("info", help="show channels, axes, shape and pixel size of an image")
    info.add_argument("image", type=Path)
    info.add_argument("--series", type=int, default=0, help="image/scene index in multi-image files")
    info.add_argument("--axes", help="axis order for files without metadata, e.g. CYX")

    run = sub.add_parser("run", help="analyse an image or every image in a folder",
                         epilog="Channels are given by index (0-based) or name. Example: fociscope2d run "
                                "cells.tif --dapi DAPI --foci GFP --phase 0 --count-in nucleus,cytoplasm")
    run.add_argument("inputs", nargs="+", type=Path, help="image files and/or folders (subfolders are included)")
    run.add_argument("--channel-files", metavar="ENDINGS",
                     help="when each channel is its own file: the file name endings, e.g. DAPI,DsRed; "
                          "use the same words for --dapi and --foci")
    run.add_argument("--dapi", help="DAPI channel (index or name)")
    run.add_argument("--foci", action="append", help="foci channel (index or name); repeat for several")
    run.add_argument("--phase", help="phase-contrast channel for cell outlines (index or name)")
    run.add_argument("--count-in", action="append", metavar="COMPARTMENTS",
                     help="where to count: nucleus, cytoplasm, cell, all, outside (comma-separated); "
                          "required with --phase")
    run.add_argument("--out", type=Path, default=Path("results"), help="output folder (default: results)")
    run.add_argument("--pixel-size", type=float, nargs=2, metavar=("Y", "X"),
                     help="pixel size in microns, overriding the file metadata")
    run.add_argument("--params", type=Path, help="start from a saved params.json (exact rerun)")
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                     help="set any parameter, e.g. --set detection.snr_min=3 (repeatable)")
    run.add_argument("--nucleus-method", choices=["auto", "manual"],
                     help="manual uses the nucleus boundaries drawn in the window (<image>_nuclei.json)")
    run.add_argument("--cell-method", choices=["classical", "cellpose", "manual"],
                     help="manual uses the boundaries drawn in the window (<image>_cells.json)")
    run.add_argument("--keep-border-nuclei", action="store_true", help="count nuclei touching the image edge")
    run.add_argument("--keep-border-cells", action="store_true", help="count cells touching the image edge")
    run.add_argument("--series", type=int, help="image/scene index in multi-image files")
    run.add_argument("--axes", help="axis order for files without metadata, e.g. CYX")
    loud = run.add_mutually_exclusive_group()
    loud.add_argument("-v", "--verbose", action="store_true", help="debug messages")
    loud.add_argument("-q", "--quiet", action="store_true", help="warnings and errors only")

    sub.add_parser("gui", help="open the graphical interface (needs the gui extra)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    saved = (list(log.handlers), log.level, log.propagate)
    try:
        if args.command == "info":
            return _info(args)
        if args.command == "gui":
            return _gui()
        return _run(args)
    except MissingExtraError as exc:
        _error(str(exc))
        return 1
    except FociscopeError as exc:
        _error(str(exc))
        return 2
    finally:  # leave the logger as it was (matters when main() is called from Python)
        log.handlers[:] = saved[0]
        log.setLevel(saved[1])
        log.propagate = saved[2]


def _error(msg: str) -> None:
    sys.stderr.write(f"fociscope2d: error: {msg}\n")


def _setup_logging(verbose: bool = False, quiet: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.WARNING if quiet else logging.INFO
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s" if not verbose else
                                           "%(levelname)s %(name)s: %(message)s"))
    handler.setLevel(level)
    log.addHandler(handler)
    log.setLevel(level)
    log.propagate = False


def _info(args: argparse.Namespace) -> int:
    from fociscope2d.io import read_metadata

    meta = read_metadata(args.image, series=args.series, axes=args.axes)
    out = sys.stdout
    size = meta["pixel_um_yx"]
    out.write(f"file:        {meta['file']}\n")
    out.write(f"reader:      {meta['reader']} (axes in file: {meta['source_axes']})\n")
    out.write(f"shape:       {meta['channels']} channels x {meta['y']} y x {meta['x']} x ({meta['dtype']})\n")
    if size:
        out.write(f"pixel (um):  y {size[0]:.4g}  x {size[1]:.4g}\n")
    else:
        out.write("pixel (um):  missing; give it with --pixel-size Y X when running\n")
    out.write("channels:\n")
    for i, name in enumerate(meta["channel_names"]):
        out.write(f"  {i}  {name or '(no name)'}\n")
    for note in meta["notes"]:
        out.write(f"note: {note}\n")
    return 0


def _gui() -> int:
    try:
        from fociscope2d.gui import launch
    except ImportError as exc:
        raise MissingExtraError("the GUI needs the optional extra: pip install 'fociscope2d[gui]'") from exc
    return launch()


def params_from_args(args: argparse.Namespace) -> Params:
    """Build Params from parsed ``run`` arguments (without the interactive compartment prompt)."""
    p = Params.from_json(args.params) if args.params else Params()
    if args.channel_files is not None:
        p.channel_files = args.channel_files
    if args.dapi is not None:
        p.dapi = args.dapi
    if args.foci:
        p.foci = [c.strip() for item in args.foci for c in item.split(",") if c.strip()]
    if args.phase is not None:
        p.phase = None if args.phase.lower() == "none" else args.phase
    if args.count_in:
        p.count_in = parse_count_in(",".join(args.count_in))
    if args.pixel_size:
        p.pixel_size_um = tuple(args.pixel_size)
    if args.nucleus_method:
        p.nucleus.method = args.nucleus_method
    if args.cell_method:
        p.cells.method = args.cell_method
    if args.keep_border_nuclei:
        p.nucleus.drop_border = False
    if args.keep_border_cells:
        p.cells.drop_border = False
    if args.series is not None:
        p.series = args.series
    if args.axes:
        p.axes = args.axes
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep:
            raise ParameterError(f"--set needs KEY=VALUE, got {item!r} (e.g. --set detection.snr_min=3)")
        p.set_value(key.strip(), value.strip())
    p.__post_init__()
    return p


def _is_interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def ask_count_in() -> tuple[str, ...]:
    """Numbered multiple-choice prompt for the compartments (no default)."""
    out = sys.stdout
    out.write("A phase channel is set, so choose where to count foci (several allowed, e.g. 1,2):\n")
    for i, name in enumerate(_CHOICES, 1):
        hint = {"all": " (nucleus, cytoplasm and cell)", "outside": " (quality check: foci in no cell)"}.get(name, "")
        out.write(f"  {i}  {name}{hint}\n")
    while True:
        out.write("count in: ")
        out.flush()
        line = sys.stdin.readline()
        if not line:
            raise ParameterError(COUNT_IN_REQUIRED)
        picks = [s.strip() for s in line.replace(" ", ",").split(",") if s.strip()]
        try:
            names = [_CHOICES[int(s) - 1] if s.isdigit() and 1 <= int(s) <= len(_CHOICES) else s for s in picks]
            if names:
                return parse_count_in(names)
        except ParameterError:
            pass
        out.write(f"Please enter numbers 1-{len(_CHOICES)} or names, separated by commas.\n")


def _run(args: argparse.Namespace) -> int:
    from fociscope2d.io import group_channel_files, read_image, resolve_channel
    from fociscope2d.pipeline import analyze_batch, find_images

    _setup_logging(args.verbose, args.quiet)
    p = params_from_args(args)
    if p.phase is not None and not p.count_in:
        if not _is_interactive():
            raise ParameterError(COUNT_IN_REQUIRED)
        p.count_in = ask_count_in()
    p.validate()
    paths = find_images(args.inputs)
    # check the channels against the first image before the batch starts
    source = paths[0]
    if p.channel_files:
        sets, problems = group_channel_files(paths, p.channel_files)
        if not sets:
            raise ParameterError("No complete set of channel files found for the endings "
                                 f"{', '.join(p.channel_files)}. " + "; ".join(
                                     f"{Path(k).name}: {v}" for k, v in list(problems.items())[:4]))
        source = sets[0]
    first = read_image(source, series=p.series, axes=p.axes)
    for role, spec in (("DAPI", p.dapi), ("phase", p.phase), *[("foci", c) for c in p.foci]):
        if spec is not None:
            resolve_channel(spec, list(first.channel_names), role)
    first.require_pixel(p.pixel_size_um)
    del first
    log.info("counting in: %s", ", ".join(c for c in COMPARTMENTS if c in (p.count_in or ())))
    res = analyze_batch(paths, p, args.out)
    n_ok = len(res.summary.image.unique()) if not res.summary.empty else 0
    sys.stdout.write(f"{n_ok} image(s) analysed, results in {res.run_dir}\n")
    if res.failed:
        for path, msg in res.failed.items():
            _error(f"{Path(path).name}: {msg}")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
