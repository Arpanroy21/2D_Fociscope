# 2D_Fociscope for first-time users

This guide explains how the code is organised. To install and run the program, start with the
[README](../README.md). You don't need to know how to program to follow parts 1 to 3.

## 1. What the program does

You give it a microscope image with a nucleus stain (usually DAPI) and one or more channels with small
bright spots, called foci. It finds each nucleus, finds each spot, works out which nucleus or cell each
spot belongs to, and counts them. It does not know what your spots mean biologically.

## 2. Words used here

| Word | Meaning |
|---|---|
| Focus (plural foci) | one small bright spot |
| Channel | one colour of the image, such as DAPI or DsRed |
| Pixel size | how wide one dot of the image is in real life, in microns |
| Compartment | where a spot is: nucleus, cytoplasm, whole cell, or outside every cell |
| Phase image | a phase-contrast picture, used only to find where each cell ends |
| Segmentation | drawing outlines around nuclei or cells by computer |
| SNR | signal-to-noise ratio: how much a spot stands out from its surroundings |

## 3. What happens inside, step by step

```
image file
   |  io/          read the file into one standard shape: channel, height, width
   v
DAPI channel ----> segment/nuclei.py   outline each nucleus (or use the ones you drew)
phase channel ---> segment/cells.py    outline each cell (only if there is a phase image; or use the ones you drew)
   |
   v
assign.py          make a map: nucleus, cytoplasm, outside
foci channel ----> detect.py           find the spots
   |
   v
assign.py          give each spot a cell and compartment, then count
   |
   v
outputs.py         write tables and settings
figures.py         draw the pictures
```

`pipeline.py` calls these in order. If you read only one file, read its `analyze_image` function.

## 4. The files

```
README.md                main documentation
USER_GUIDE.md            step-by-step instructions for new users
TESTING.md               a short test with the example images
CHANGELOG.md             what changed in each version
CITATION.cff             how to cite the software
LICENSE                  MIT: free to use and change
pyproject.toml           package name, version and the libraries it needs
Start_2DFociscope.command  double-click launcher for macOS
sample_data/             two example images
docs/                    this guide, example pictures, accuracy results
scripts/                 two helper programs
src/fociscope2d/         the program itself
tests/                   automatic checks
```

### The program (`src/fociscope2d/`)

| File | Job |
|---|---|
| `__init__.py` | what you get with `import fociscope2d` |
| `pipeline.py` | runs the whole analysis for one image or a batch |
| `params.py` | every setting, its default and the checks on it |
| `errors.py` | the kinds of error message |
| `io/__init__.py` | picks the reader for a file and finds channels by name |
| `io/model.py` | the standard image object and axis ordering |
| `io/tiff.py` | TIFF, OME-TIFF and Fiji files |
| `io/channels.py` | images saved as one file per channel |
| `io/vendor.py` | Zeiss, Nikon and Leica files |
| `segment/nuclei.py` | nucleus outlines from DAPI |
| `segment/cells.py` | cell outlines and matching cells to nuclei |
| `outlines.py` | saving and reading cell and nucleus boundaries drawn by hand |
| `draw.py` | the window for drawing cell and nucleus boundaries |
| `segment/cellpose_backend.py` | the optional Cellpose method |
| `segment/_common.py` | small shared helpers |
| `detect.py` | spot finding |
| `assign.py` | compartment map, spot assignment and count tables |
| `outputs.py` | folders, tables, settings and the log |
| `figures.py` | all pictures |
| `cli.py` | the `fociscope2d` command |
| `gui.py` | the window. It does no analysis itself. |
| `synthetic.py` | makes artificial images with known spots |
| `evaluate.py` | compares found spots with the known ones |

`scripts/benchmark.py` measures accuracy on artificial images. `scripts/example_figures.py` remakes the
README pictures.

### The tests (`tests/`)

Each `test_*.py` file checks the part of the program with the matching name; `test_counts.py` checks the
totals against artificial images with known answers. `conftest.py` holds shared setup.

## 5. Changing the code

Install an editable copy as described under Development in the README, then run `pytest` and
`ruff check .` after each change.

| To change | Open |
|---|---|
| a default setting | `params.py` |
| how spots are found | `detect.py` |
| how nuclei are outlined | `segment/nuclei.py` |
| a column in a table | `assign.py` (and `tests/test_outputs.py`) |
| a picture | `figures.py` |
| a command-line option | `cli.py` |
| the window | `gui.py` |

Don't add your own microscope images or results to the repository. `.gitignore` excludes the usual image
types, `results/` and `Raw Data/`; only the two files in `sample_data/` are allowed.
