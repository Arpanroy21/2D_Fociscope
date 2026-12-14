# 2D_Fociscope User Guide (Mac)

This guide is for people who have never used a program like this. It takes you from download to results in
five steps.

## Step 1. Install Python (only once)

Python is the free software that 2D_Fociscope runs on.

1. Go to https://www.python.org/downloads/
2. Press the yellow **Download** button.
3. Open the downloaded file and follow the installer.

You need version 3.11 or newer.

## Step 2. Download 2D_Fociscope

1. On the 2D_Fociscope page on GitHub, press the green **Code** button.
2. Choose **Download ZIP**.
3. Open your Downloads folder and double-click the ZIP file to unzip it.

Keep all the files together in that folder.

## Step 3. Start the program

Open the unzipped folder and double-click **Start_2DFociscope.command**.

A black or white text window (Terminal) opens, and then the program window. Leave the text window open
while you work.

The first start takes a few minutes and needs internet, because it installs what the program needs. Later
starts are quick.

## Step 4. If your Mac blocks the file

Macs are careful with files from the internet. If you see a message that the file cannot be opened:

1. Press **Done** to close the message.
2. Open the Apple menu, then **System Settings**, then **Privacy & Security**.
3. Scroll down and press **Open Anyway**.
4. Double-click **Start_2DFociscope.command** again.

You only do this once.

## Step 5. Count your foci

In the program window, work from top to bottom.

1. **Files.** Press **Add folder...** and choose the folder with your images. To practise, choose the
   `sample_data` folder that came with the download. Choose an output folder for the results.
2. **Channels.** The program looks at your files and picks the answer to **How are your images saved?**
   Check that it is right.
   - **One file holds all the colours**: the choices read `Channel 1`, `Channel 2` and so on.
   - **Each colour is its own file**: the choices are taken from your file names, such as `C1` and `C2`.

   Then choose the nucleus stain under **Nuclei (DAPI)** and tick the spot channel under **Foci**. The
   program does not guess which colour is which. Leave **Phase** as `none` unless you have a phase picture.
   For the practice images: Nuclei is `Channel 1: DAPI`, and tick `Channel 2: DsRed`.
3. Press **Preview selected image** and look at the picture. Nuclei are outlined in blue and counted spots
   are circled. If it looks wrong, do not trust the numbers.
4. Press **Run batch**. All the images are counted.

For the practice images you should see about 1254 foci in 22 nuclei for Test1, and 851 foci in 51 nuclei
for Test2.

### If each colour is saved as its own file

Add the folder, or add the files one after another with **Add files...**. They can be in different folders
when there is only one image.

For one image, any two names work, such as `C1.tif` and `C2.tif`. For several images, give the files of one
image the same name apart from the ending:

    cell1_C1.tif    cell1_C2.tif
    cell2_C1.tif    cell2_C2.tif

Names made by Fiji's Split Channels (`C1-cell1.tif`, `C2-cell1.tif`) also work.

### If you have a phase picture: nucleus and cytoplasm

Choose the phase picture under **Phase**. In box 3, choose how the cell boundaries are found:

- **Find them automatically**: quickest, but check the picture, because it is often wrong on real phase
  images.
- **I draw them myself**: press **Draw cell boundaries...**. In the window that opens, hold the mouse button
  and draw around one cell, then let go. Or click point by point around it and click your first point again.
  Do this for every cell you want counted, then press **Save boundaries**. **Undo** takes back a mistake.

Tick **Nucleus** and **Cytoplasm** under **Count foci in**, then press **Preview selected image** or **Run
batch**. Only the cells you drew are counted. Your drawings are saved next to the image (a file ending in
`_cells.json`), so you draw each image only once.

## Your results


Open the output folder you chose, then the newest folder inside it.

- **summary.csv** opens in Excel. There is one line per image, with the number of nuclei and foci.
- Each image has its own folder. **overlay_...png** shows what was found. **nuclei_counts.csv** has one
  line per nucleus.

Before you rely on the numbers, count the spots in a few nuclei by eye and compare.

## Things to know

- Use single images, saved as TIFF, or as the Zeiss `.czi` format. JPG and PNG do not work.
- Nikon `.nd2` and Leica `.lif` files need an extra step; see the README.
- Use the same microscope settings for images you want to compare.
