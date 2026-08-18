# Data

This directory's contents are not tracked in version control (see the repository's `.gitignore`): several files are large geospatial rasters, one is a non-redistributable personal photograph, and the SIFT test pair is not bundled at all. This document specifies exactly what each script expects, so the dataset can be reproduced locally.

By default, every script resolves paths relative to `<repository_root>/Data/`. To use a different location instead, set the `AIP_DATA_DIR` environment variable (see `src/common/paths.py`).

## Landsat-9 Multispectral Imagery

**Files:** `Landsat-9/B1.TIF` through `Landsat-9/B11.TIF`, `Landsat-9/QA_PIXEL.TIF`
**Used by:** `item01`, `item02`, `item06`

A Landsat-9 Collection 2 Level-1/2 scene, one GeoTIFF per spectral band. Any scene may be downloaded from the USGS [EarthExplorer](https://earthexplorer.usgs.gov/) or [Machine-to-Machine (M2M) API](https://m2m.cr.usgs.gov/), or via the [Landsat public dataset on AWS](https://registry.opendata.aws/usgs-landsat/). Place the individual band files directly in this folder. Bands 1–6 are required for the PCA in `item06`; band 5 alone suffices for `item01` and `item02`.

## SPOT Satellite Scene and Ground Control Points

**Files:** `Imag_03_Spot.jpg`, `Image_03_Spot_Coordinates.txt`, `DEM.tif`
**Used by:** `item04`, `item05`

A SPOT satellite scene, an accompanying ground-control-point (GCP) file (whitespace-separated columns: point number, image *x*, image *y*, ground *X*, ground *Y*, ground *Z*), and a Digital Elevation Model covering the same footprint. If substituting a different scene, ensure the GCP file provides a sufficient number of well-distributed points for the higher-order polynomial models to remain well-conditioned.

## SIFT Test Image Pair

**Files:** `Eiffel3.jpg`, `Eiffel4.jpg`
**Used by:** `item07` (SIFT)

Not included, as these are not this project's images to redistribute. Any two photographs of the same subject from differing viewpoints are suitable; the original coursework referenced a public tutorial's Eiffel Tower pair, available at:
https://www.analyticsvidhya.com/blog/2019/10/detailed-guide-powerful-sift-technique-image-matching-python/

Place your chosen pair here as `Eiffel3.jpg` / `Eiffel4.jpg`, or supply explicit paths at runtime:

```bash
python src/item07_sift.py --image1 <path> --image2 <path>
```

## Auxiliary Test Images

**Files:** `Parrot.png`, `Butterfly.png`, `circles.png`, `rect.png`, `Opening.png`
**Used by:** `item11` (clustering), `item12` (superpixels), `item13` (morphology)

Any natural photograph is suitable for the clustering scripts (K-Means, ISODATA, SLIC); any binary or cleanly thresholdable shape image is suitable for the morphology scripts. Substitute your own by updating the filename referenced in the relevant script's `main()`.

## Personal Photograph

**File:** `IMG_5879.JPG`
**Used by:** `item08` (LoG), `item09` (DoG), `item10` (Canny)

Any photograph works equally well for these edge-detection demonstrations; this particular file is withheld as it is a personal image rather than a generic, reusable asset. Point the scripts at an image of your own.
