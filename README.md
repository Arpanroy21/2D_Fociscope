# 2D_Fociscope

2D_Fociscope counts foci (small bright spots) in fluorescence images. You give it a picture with a nucleus
stain such as DAPI and one or more foci channels; it outlines the nuclei, finds the spots, and writes a
count for every nucleus, plus pictures you can check by eye. With a phase-contrast channel it also outlines
cells and counts in the cytoplasm.

The program and the command are called `fociscope2d`. It runs on your own computer; your images are not
sent anywhere.

It can be wrong. Look at the check pictures before you use the numbers.

## Contents

- [What you need](#what-you-need)
- [Quick start on a Mac](#quick-start-on-a-mac)
- [Install on any computer](#install-on-any-computer)
- [Try the example images](#try-the-example-images)
- [Your own images](#your-own-images)
- [One file per channel](#one-file-per-channel)
- [Command line](#command-line)
- [Counting in the cell and nucleus](#counting-in-the-cell-and-nucleus)
- [What you get](#what-you-get)
- [Settings](#settings)
- [How it works](#how-it-works)
- [Accuracy and limits](#accuracy-and-limits)
- [When something goes wrong](#when-something-goes-wrong)

New to this kind of program? Follow the [User Guide](USER_GUIDE.md). A plain-language tour of the code is in [docs/CODEBASE_GUIDE.md](docs/CODEBASE_GUIDE.md).

## What you need

- Python 3.11 or newer, from [python.org](https://www.python.org).
- Internet for the first installation, which downloads the libraries the program uses.
- Single images with a nucleus channel and at least one foci channel in the same file.

## Quick start on a Mac

1. On the GitHub page, press **Code**, then **Download ZIP**, and unzip it.
2. Double-click `Start_2DFociscope.command`. The first start installs what it needs into
   `~/.venvs/fociscope2d` and takes a few minutes. Then the window opens.
3. If macOS blocks the file because it was downloaded, open System Settings, Privacy & Security, press
   **Open Anyway**, and double-click it again.

Keep `Start_2DFociscope.command` inside its folder; it does not work on its own.

## Install on any computer

Install [Git](https://git-scm.com), then make a private Python environment in a folder of your choice:

```bash
python3 -m venv .venv
```

Switch it on (Mac or Linux):

```bash
source .venv/bin/activate
```

On Windows use `python` for `python3`, and switch it on with `.venv\Scripts\activate`. Then install:

```bash
pip install "fociscope2d[gui,czi] @ git+https://github.com/Arpanroy21/2D_Fociscope"
```

The words in square brackets are optional parts:

| Extra | Adds |
|---|---|
| `gui` | the window |
| `czi` | reading Zeiss `.czi` files |
| `nd2` | reading Nikon `.nd2` files |
| `lif` | reading Leica `.lif` and `.lof` files |
| `formats` | all three readers |
| `cellpose` | a neural-network method for outlining cells (large download) |

Switch the environment on again each time you open a new terminal.

## Try the example images

`sample_data/` holds `Test1.ome.tif` and `Test2.ome.tif`, at about 0.11 um per pixel. `Test2` has two channels,
`DAPI` and `DsRed`. `Test1` has a third channel, `Phase`, so you can try cell outlines. That phase picture is
synthetic: it was drawn by a program around the real nuclei and foci of `Test1`, because no phase picture of this
field exists. It is good for practising the drawing and the cytoplasm counts, not for judging cell outlining on
real phase images.

In the window (`fociscope2d gui`, or the Mac launcher):

1. Press **Add folder...** and choose `sample_data`.
2. Under Channels, set DAPI to `DAPI` and tick `DsRed` under Foci. Leave Phase as `none`.
3. Choose an output folder.
4. Press **Preview selected image**, look at the picture, then press **Run batch**.

To try the cell outlines, add `Test1.ome.tif` on its own (the folder would also include `Test2`, which has no
phase channel) and set Phase to `Phase`. In box 3, choose where to count, and whether each outline is found or
drawn. See [Counting in the cell and nucleus](#counting-in-the-cell-and-nucleus).

Or in the terminal, from the downloaded folder:

```bash
fociscope2d run sample_data --dapi DAPI --foci DsRed --out results
```

With the default settings and no phase channel you should get about these numbers. Edge nuclei are left out.

| Image | Nuclei | Foci in nuclei | Mean per nucleus |
|---|---|---|---|
| Test1 | 22 | 1254 | 57.0 |
| Test2 | 51 | 851 | 16.7 |

These are what the program finds. They have not been checked against a hand count.

## Your own images

- TIFF, OME-TIFF or Fiji hyperstack, or `.czi`, `.nd2`, `.lif` with the matching extra. JPG and PNG are
  not accepted.
- The channels can be in one file, or [one file per channel](#one-file-per-channel).
- Single images only. A file with several image planes per channel is refused.
- In a time series, only the first time point is used.
- If the file does not record the pixel size, give it with `--pixel-size Y X` (microns), or type it in the
  window.
- A merged colour picture can be read, but it only works if each stain is a pure red, green or blue.
  The original channels are better.
- Use the same microscope settings and the same program settings for images you compare.

### One file per channel

The window looks at the files you add. When each holds a single channel it selects **Each colour is its own
file**, finds the channels from the file names and lists them under **Nuclei (DAPI)**, **Foci** and
**Phase**, for you to assign. You can change the choice by hand.

For one image any names work (`C1.tif`, `C2.tif`). For several images the names should differ only in the
channel part:

```
cell1_DAPI.tif   cell1_DsRed.tif
cell2_DAPI.tif   cell2_DsRed.tif
```

The channel part follows `_`, `-`, a space or a dot. Fiji's `C1-cell1.tif`, `C2-cell1.tif` also works, as
does a folder per image holding `DAPI.tif` and `DsRed.tif`. On the command line:

```bash
fociscope2d run my_folder --channel-files DAPI,DsRed --dapi DAPI --foci DsRed --out results
```

All files of one image must have the same size. A colour picture of a single stain (for example a blue DAPI
export) is accepted. Images with a missing file are reported and skipped. A folder should hold either
multi-channel files or single-channel files, not both.

## Command line

See which channels a file has:

```bash
fociscope2d info cells.ome.tif
```

```
file:        cells.ome.tif
reader:      tifffile (OME) (axes in file: CYX)
shape:       3 channels x 385 y x 385 x (uint16)
pixel (um):  y 0.13  x 0.13
channels:
  0  DAPI
  1  FOCI
  2  PHASE
```

Channels are named by these numbers or names. To count in nuclei:

```bash
fociscope2d run cells.ome.tif --dapi DAPI --foci FOCI --out results
```

You can list several files or folders. Folders are searched including their subfolders. Repeat `--foci`
for several foci channels. `fociscope2d run --help` lists every option.

To make an artificial practice image like the one above:

```bash
python -c "from fociscope2d.synthetic import make_synthetic; make_synthetic(0).save_tiff('cells.ome.tif')"
```

From Python:

```python
import fociscope2d

params = fociscope2d.Params(dapi="DAPI", foci=["FOCI"])
result = fociscope2d.analyze_image("cells.ome.tif", params)
print(result.summary)
fociscope2d.write_outputs(result, "results")
```

## Counting in the cell and nucleus

![How 2D_Fociscope counts foci](docs/counting_methods_schematic.png)

With only a DAPI channel, foci are counted in the nuclei. A third channel with a phase-contrast (or
brightfield) picture of the same field marks where each cell ends; choose it under **Phase**. Box 3 then asks
two things.

**Where to count.** Choose one. The program does not choose for you.

- **The whole cell.** Foci in the nucleus and the cytoplasm together. Needs cell boundaries.
- **The nucleus only.** Needs nucleus boundaries; the phase picture is not used.
- **Nucleus and cytoplasm.** Counts separately in the nucleus and in the rest of the cell. Needs both.

A tick box adds a count of foci outside every cell, as a quality check.

**How each boundary is made.** For the cell and for the nucleus, choose to find it automatically or to draw it:

- **Cell, automatic.** The program outlines the cells from the phase picture.
- **Cell, drawn.** Press **Draw cell boundaries...**. The cells are drawn on the phase picture, with the nuclei
  shown in blue behind them.
- **Nucleus, automatic.** The nuclei are found from the DAPI channel. This is the usual choice.
- **Nucleus, drawn.** Press **Draw nucleus boundaries...**. The nuclei are drawn on the DAPI picture.

Trace around an outline while holding the mouse button, or click point by point and click the first point
again. Backspace takes back a mistake. When several images need drawing, the window takes them one after
another, shows which image of how many, and has a **Skip this image** button. Press Preview or Run batch
and the drawing windows open for each image that has no outline yet. For the whole cell, nuclei are still
found from DAPI, to match them to the cells.

With drawn cells only the cells you draw are counted, including any at the image edge. Nuclei outside them are
greyed and left out. The boundaries are saved next to the image as `<image>_cells.json` and
`<image>_nuclei.json` and reused; press the button again to change them.

On the command line, `--cell-method manual` and `--nucleus-method manual` use the saved boundaries, and
`--count-in` takes any combination of `nucleus`, `cytoplasm`, `cell` and `outside`. The window offers the three
choices above, so a settings file that counts in the cytoplasm alone shows as "nucleus and cytoplasm".

```bash
fociscope2d run cells.ome.tif --dapi DAPI --foci FOCI --phase PHASE --count-in all --out results
```

![The window with drawn cell and nucleus boundaries](docs/screenshots/main_window.png)

![Drawing a cell](docs/screenshots/draw_cells.png)

![Drawing a nucleus](docs/screenshots/draw_nuclei.png)

The built-in (`classical`) outlining is often wrong on real phase images. Check `phase_cells.png`. The
`cellpose` method, chosen with `--cell-method cellpose`, is the alternative.

![Cell and nucleus outlines on an artificial phase image](docs/images/phase_cells.png)

## What you get

Each run makes a new folder, `fociscope2d_<date>-<time>`, inside your output folder.

| File | Contents |
|---|---|
| `summary.csv` | one line per image and foci channel. Start here. |
| `params.json` | every setting used; give it back with `--params` to repeat a run |
| `run.log` | messages and warnings |
| `<image>/nuclei_counts.csv` | one line per nucleus (without a phase channel) |
| `<image>/cells_counts.csv` | one line per cell (with a phase channel) |
| `<image>/foci_table.csv` | one line per spot |
| `<image>/overlay_<channel>.png` | the check picture |
| `<image>/brightness_<channel>.png` | how bright the spots are |
| `<image>/nuclei_labels.tif`, `cells_labels.tif` | the outlines, for Fiji |
| `<image>/phase_cells.png` | cell outlines (with a phase channel) |

When the images come from several folders (say one per condition), results are grouped into folders of the
same names and `summary.csv` gets a `folder` column.

![Check picture from an artificial image](docs/images/overlay.png)

In the check picture, nuclei are outlined in blue and cells in yellow. Circles are spots counted in a
nucleus, squares are spots counted in the cytoplasm, and crosses are spots that were not counted. Grey
outlines are objects touching the image edge. A dashed marker is within one pixel of a boundary.

`foci_table.csv` has these columns: `image`, `channel`, `focus_id`, `cell_id`, `nucleus_id`,
`compartment`, `counted`, `excluded_reason`, `x_um`, `y_um`, `x_px`, `y_px`, `area_um2`,
`peak_intensity`, `mean_intensity`, `local_background`, `local_snr`. A `cell_id` or `nucleus_id` of 0
means none.

When a spot is not counted, `excluded_reason` says why:

| Value | Meaning |
|---|---|
| `outside` | in no nucleus or cell, and `outside` was not chosen |
| `edge_nucleus` | in a nucleus touching the image edge |
| `edge_cell` | in a cell touching the image edge, or holding such a nucleus |
| `no_cell` | in a nucleus that has no cell outline, and `nucleus` was not chosen |
| `not_selected` | in a compartment you did not choose |
| `gated` | too dim for the brightness filter (off unless you turn it on) |

## Settings

Change any setting with `--set name=value`, or under **Advanced** in the window. The ones you are most
likely to need:

| Setting | Default | What it does |
|---|---|---|
| `detection.snr_min` | 2.5 | how much a spot must stand out; higher finds fewer spots |
| `detection.diameter_min_um` | 0.3 | smallest spot |
| `detection.diameter_max_um` | 0.8 | largest spot |
| `detection.min_distance_um` | 0.5 | spots closer than this count as one |
| `detection.brightness_gate` | false | drop a dim group of detections |
| `nucleus.threshold` | local | `local` copes with uneven or dim DAPI; `otsu` uses one level for the image |
| `nucleus.local_block_um` | 25 | size of the neighbourhood for `local` |
| `nucleus.smooth_um` | 1.0 | blur before outlining |
| `nucleus.min_area_um2` | 20 | smaller objects are not nuclei |
| `nucleus.split_um` | 4.0 | touching nuclei with centres closer than this stay together |
| `nucleus.split_prominence_um` | 0.3 | how clear the neck must be to split two nuclei |
| `nucleus.drop_border` | true | leave out nuclei touching the edge |
| `cells.method` | classical | or `cellpose` |
| `cells.min_area_um2` | 50 | smaller cells are dropped |
| `cells.multinucleated` | flag | or `split` |
| `cells.drop_border` | true | leave out cells touching the edge |
| `output.label_images` | true | write the outline images |

If spots are clearly being missed, lower `detection.snr_min` a little and check the picture again. If
noise is being counted, raise it.

## How it works

1. The DAPI channel is blurred slightly, split into nucleus and background by a threshold, and touching
   nuclei are separated by their shape.
2. With a phase channel, each nucleus is the starting point for one cell.
3. In each foci channel the background is subtracted, round peaks of about the expected size are picked
   out, and peaks that stand out too little from their surroundings are dropped.
4. Each spot is assigned by the position of its centre: nucleus, cytoplasm or outside.
5. Spots are counted per nucleus or cell, and the tables and pictures are written.

## Accuracy and limits

Measured on artificial images, where the true spots are known. These are a best case: the images were made
by the same project that analyses them, and they are cleaner than real ones. "SNR" is how far a typical
spot stands above the noise.

| SNR | Spots found | False spots | Count error, nuclei | Count error, cytoplasm |
|---|---|---|---|---|
| 4 | 62% | none | -49% | -27% |
| 6 | 78% | none | -27% | -17% |
| 8 | 90% | none | -14% | -7% |
| 12 | 96% | none | -4% | -4% |

In words: what it reports is rarely noise, but it misses dim spots, so counts are too low when the images
are noisy. The full table is in [docs/benchmark](docs/benchmark/benchmark_table.md).

- Spots that are packed together are counted as fewer.
- A single image cannot show whether a spot lies above or below a nucleus or inside it.
- The default `local` threshold keeps dim nuclei, but can draw evenly bright nuclei too small, which loses
  spots near their rim. If the outlines look tight, try `--set nucleus.threshold=otsu`.
- Saturated pixels and very uneven illumination make counts less reliable.
- The `.nd2` and `.lif` readers have not been tried on a real file.
- There are no statistics: comparing conditions is up to you.

Before trusting a result, count the spots in a few nuclei by eye and compare.

## When something goes wrong

| What you see | What to do |
|---|---|
| `Python 3.11 or newer is needed` | install it from python.org and start again |
| `No supported images found` | check the file types, and install the reader extra for `.czi`, `.nd2` or `.lif` |
| `has N image planes per channel` | save the one plane you want as its own file |
| `pixel size not found` | give `--pixel-size Y X`, or type it in the window |
| `No cell boundaries drawn` | draw them in the window, or choose to find them automatically |
| `--count-in is required` | with a phase channel you must say where to count |
| the window does not open in a folder synced by iCloud | install into an environment outside that folder; the Mac launcher already does |
| `no complete set of channel files` | give the files of one image the same name apart from the channel part |

## Development

```bash
git clone https://github.com/Arpanroy21/2D_Fociscope
```

```bash
cd 2D_Fociscope
```

With an environment switched on:

```bash
pip install -e ".[dev,gui]"
```

```bash
pytest
```

```bash
ruff check .
```

`python scripts/benchmark.py` repeats the accuracy measurement and `python scripts/example_figures.py`
remakes the pictures.

## Licence and citation

MIT licence, see [LICENSE](LICENSE). To cite the software, see [CITATION.cff](CITATION.cff).
