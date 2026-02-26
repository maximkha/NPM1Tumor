# Image-based quantification for TMA IHC slides

This repository contains the code used for the image-based quantification workflow. The core idea is to calibrate a color threshold to select stained pixels, then quantify signal intensity from those pixels in grayscale.

The workflow is organized as four stages:

1. imaging stained TMAs into a pyramidal whole-slide file,
2. extracting/correcting core positions and saving high-resolution core crops,
3. manually discarding cores with visual defects that would bias measurement, and
4. calibrating a color threshold by grid search (tumor vs normal) and measuring remaining samples.

Intermediate artifacts (core positions, cropped images, intensity outputs) are saved.

## What's in this repo

The code maps directly onto the stages above.

- `image_extraction.py` implements core position extraction and high-resolution core cropping from a whole-slide image. It detects candidate cores from a low-resolution slide view using a Hough Circle Transform (OpenCV), removes likely false positives using an empirical neighbor-distance rule, then supports manual correction of remaining mistakes before saving numbered core crops.

- `grid_estimator.py` contains helper logic for neighborhood-based filtering and assigning row/column grid coordinates to detected cores.

- `labelme_interface.py` supports the manual "adjust/remove markers" step by exporting detections to a LabelMe JSON file and importing edited markers back in.

- `calibrate_and_measure.py` implements calibration and measurement. It samples a small set of core images from each class (tumor vs normal), performs a grid search over hue/saturation bounds to maximize the mean difference between classes, then applies the selected threshold to the rest of the samples and saves the resulting intensities. Calibration samples are excluded from downstream plots to avoid bias.

- Notebooks (`generate_splits.ipynb`, `plot_split.ipynb`) are used to create analysis splits and generate plots based on saved intensities.

## Dependencies

This workflow uses Python plus common scientific packages. In particular:

- OpenCV (`cv2`) for Hough circle detection, HSV conversion, and masking
- `slideio` for reading pyramidal whole-slide images
- `labelme` for manual correction of detected core markers
- `numpy`, `pandas`, `scipy`, `matplotlib`, `joblib`, `tqdm`

Note: this repo is intended to run in a Windows environment as written.

## How to run the workflow

The scripts assume you will edit a few paths/parameters to match your slide files and folder layout.

### 1) Imaging (input)

Start from a scanned whole-slide image in a pyramidal TIFF-style format (as described in the paper). The extraction step reads this file and uses a low-resolution view for detection plus a higher-resolution scene for saving crops.

### 2) Core position extraction → cropped core images

Open `image_extraction.py` and set:

- `SLIDE_FILE` to your whole-slide file path
- `OUTPUT_PATH` to where you want cropped core images written

Then run the script. It will:

- read a low-res slide image,
- detect cores via Hough circles,
- iteratively discard false positives using neighbor-distance heuristics,
- export detections to LabelMe for manual adjustment (optional but used in the paper),
- assign row/column indices to each core,
- save high-resolution crops named by their grid coordinates.

Finalized core positions are preserved via the LabelMe JSON pathway.

### 3) Manually remove defective cores

After crops are produced, manually remove any core images with defects that would substantially distort quantification (for example air bubbles or tissue tearing), as described in the paper. The calibration/measurement stage can also accept a JSON list of invalid samples (see below).

### 4) Calibration (grid search) + measurement (intensity export)

`calibrate_and_measure.py` performs both calibration and measurement.

Conceptually it does the following:

- randomly selects a small number of samples from each class folder (tumor vs normal),
- converts each image to grayscale (for intensity) and HSV (for stained-pixel selection),
- grid-searches hue/saturation bounds to maximize the mean class difference,
- applies the selected threshold to all remaining samples,
- writes out a JSON file containing the chosen threshold and measured intensities.

Example invocation (adjust paths/values to your data):

```bash
python calibrate_and_measure.py \
  --high path/to/high_expression_folder \
  --low  path/to/low_expression_folder \
  --num 2 \
  --res 5 \
  --huelb 8 --hueub 140 \
  --satlb 0 --satub 80 \
  --out results.json
```

If you have a JSON file listing defective/invalid samples to exclude from summary comparisons, pass it with:

```bash
python calibrate_and_measure.py --invalid invalid_samples.json ...
```

The script also removes the calibration samples from the final plotting to avoid bias (since they are optimized for separation).

## Outputs

Running the workflow produces:

- per-core cropped images (high resolution) named by grid position,
- a saved record of final core positions (via the LabelMe JSON used during manual correction),
- a JSON results file containing the fitted threshold parameters and per-image measured intensities.
