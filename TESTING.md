# Testing with the example images

1. Double-click `Start_2DFociscope.command`. The first time it installs what it needs (a few minutes, with
   internet) into `~/.venvs/fociscope2d`. If macOS blocks a downloaded copy, open System Settings,
   Privacy & Security, press Open Anyway, then double-click it again.
2. Press **Add folder...** and choose `sample_data`. `Test1` and `Test2` are listed.
3. Channels: DAPI = `0 DAPI`, tick `1 DsRed` under Foci, Phase = `none`.
4. Choose an output folder, for example `results`.
5. Press **Preview selected image** and check the picture, then **Run batch**.

Expected, with default settings: Test1 has 22 nuclei and 1254 foci (57.0 per nucleus), Test2 has 51 nuclei
and 851 foci (16.7 per nucleus). Small differences between computers are possible.

## Separate files for each channel

In Fiji, or any program, save the two channels of one image as `C1.tif` (nuclei) and `C2.tif` (foci). Add
the two files one after the other with **Add files...**. The window should switch to **Each colour is its
own file** and offer C1 and C2. Assign them, preview, and compare the counts with the same image saved as
one file.

## Drawing cell boundaries

Add `sample_data/Test1.ome.tif` alone and choose its `Phase` channel (synthetic). In box 3 choose **Nucleus and
cytoplasm**, select **I draw them myself** for the cells and press Preview. The drawing window should open on
the phase picture. Draw two or three cells, save, and check that only those cells are counted and that spots
inside a nucleus are circles and spots in the cytoplasm are squares.

Then also select **I draw them myself** for the nuclei and press Preview on a new image: the cell window opens
first, then the nucleus window on the DAPI picture. Check that the nuclei you drew are the ones counted, that
**Skip this image** appears when more than one image needs drawing, and that **The nucleus only** hides the
cell choices.
