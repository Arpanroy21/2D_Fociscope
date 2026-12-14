"""Make the example figures shown in the README from a synthetic image.

Usage:  python scripts/example_figures.py [--out docs/images]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fociscope2d import Params, analyze_image
from fociscope2d.figures import overlay, phase_panel
from fociscope2d.io.model import ImageData
from fociscope2d.synthetic import make_synthetic


def shrink_png(path: Path, max_side: int = 900) -> None:
    """Downscale a PNG in place so the repository stays small."""
    from matplotlib.figure import Figure
    from matplotlib.image import imread
    from skimage.transform import resize

    img = imread(path)
    scale = max_side / max(img.shape[:2])
    if scale < 1:
        img = resize(img, (round(img.shape[0] * scale), round(img.shape[1] * scale)), anti_aliasing=True)
    h, w = img.shape[:2]
    fig = Figure(figsize=(w / 100, h / 100), dpi=100)
    fig.figimage(img)
    fig.savefig(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("docs/images"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    s = make_synthetic(0, snr=8.0, pixel_um=(0.15, 0.15))
    img = ImageData(s.image, list(s.channel_names), s.pixel_um, None, "CYX", "synthetic")
    p = Params(dapi="DAPI", foci=["FOCI"], phase="PHASE", count_in=("nucleus", "cytoplasm"))
    res = analyze_image(img, p)
    res.image = "synthetic"
    foci = res.foci[res.foci.channel == "foci"]

    paths = [overlay(res, "foci", res.data.channel(res.channels["foci"]), foci, args.out / "overlay.png"),
             phase_panel(res, args.out / "phase_cells.png")]
    for path in paths:
        shrink_png(path)
        print(f"{path}  {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
