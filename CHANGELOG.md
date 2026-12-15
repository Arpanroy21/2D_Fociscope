# Changelog

## Unreleased

- Count in the whole cell, the nucleus only, or the nucleus and cytoplasm, chosen in box 3 of the window.
- Nuclei can be drawn by hand on the DAPI picture, as well as cells on the phase picture. Each outline is found
  automatically or drawn. Saved as `<image>_nuclei.json`; command line `--nucleus-method manual`.
- The drawing session shows which image of how many and has a Skip this image button.
- `Test1.ome.tif` in `sample_data` has a third channel, a synthetic phase picture, for trying cell outlines.
- A picture in the README showing how foci are counted.
- A file you add is shown in the preview pane at once (all channels together, or one channel), before anything is run.
- After Run batch, the preview pane shows the check picture and counts of the first image analysed, instead of staying empty.

## 0.1.0

First version.

- Counts foci per nucleus in single fluorescence images, with automatic nucleus outlines from DAPI.
- With a phase channel, cell boundaries are found automatically or drawn by hand in the window.
- With a phase channel, outlines cells (classical, or Cellpose as an extra) and counts in nucleus,
  cytoplasm or whole cell.
- Channels in one file, or one file per channel; the window finds the channel files from their names.
- A header in the window with a short description and copyright line.
- Window, command line and Python interface; whole folders, including subfolders, as one batch.
- Count tables, spot table, check pictures and saved settings.
- Example images, and a double-click launcher for macOS.
