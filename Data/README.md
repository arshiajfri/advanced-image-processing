# Data

This repo's data files are not tracked in git (see `.gitignore`) --
some are large rasters, one is a personal photo, and the Eiffel Tower
pair isn't included at all. This describes what each script expects
so you can (re)populate this directory yourself.

By default every script looks here, at `<repo_root>/Data/`. To point
at a different location instead, set the `AIP_DATA_DIR` environment
variable (see `src/common/paths.py`).

## Landsat-9

`Landsat-9/B1.TIF` ... `Landsat-9/B11.TIF`, `Landsat-9/QA_PIXEL.TIF`

Used by: item01, item02, item06.

A Landsat-9 Collection 2 Level-1/2 scene, one GeoTIFF per band.
Download any scene from the USGS [EarthExplorer](https://earthexplorer.usgs.gov/)
or [USGS M2M](https://m2m.cr.usgs.gov/), or via the [Copernicus/AWS Landsat
public bucket](https://registry.opendata.aws/usgs-landsat/), and place the
individual band files directly in this folder (band 1-6 are needed for
item06's PCA; band 5 for items 1 and 2).

## SPOT image + control points

`Imag_03_Spot.jpg`, `Image_03_Spot_Coordinates.txt`, `DEM.tif`

Used by: item04, item05.

A SPOT satellite scene with a matching ground-control-point file
(whitespace-separated columns: point No, image x, image y, ground X,
ground Y, ground Z) and a DEM covering the same area, all provided by
the course. Substitute your own scene + GCPs + DEM if you don't have
the originals -- `Image_03_Spot_Coordinates.txt` needs at least a
handful of points for the polynomial models to be well-conditioned.

## Eiffel Tower image pair

`Eiffel3.jpg`, `Eiffel4.jpg`

Used by: item07 (SIFT).

Not included (not this project's to redistribute). The assignment
suggests two Eiffel Tower photos, e.g. from the tutorial at
https://www.analyticsvidhya.com/blog/2019/10/detailed-guide-powerful-sift-technique-image-matching-python/ --
any two photos of the same object from different viewpoints work.
Place them here as `Eiffel3.jpg` / `Eiffel4.jpg`, or run
`python src/item07_sift.py --image1 <path> --image2 <path>`.

## Small test images

`Parrot.png`, `Butterfly.png`, `circles.png`, `rect.png`, `Opening.png`

Used by: item11 (clustering), item12 (superpixels), item13 (morphology).

Any photo (for K-Means/ISODATA/SLIC) or binary/thresholdable shape
image (for the morphology scripts) works -- swap in your own and
update the filename in the relevant script's `main()`.

## Personal photo

`IMG_5879.JPG`

Used by: item08 (LoG), item09 (DoG), item10 (Canny).

Any photo works; this one is not included since it isn't a
generic/reusable asset. Point the scripts at your own image.
