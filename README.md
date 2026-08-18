# Advanced Image Processing -- Course Project

Thirteen self-contained image-processing exercises, implemented from
scratch in Python/NumPy wherever the exercise calls for it (FFT
filtering, transform basis functions, geometric correction, SIFT, LoG,
DoG, Canny, K-Means, ISODATA, SLIC superpixels, and mathematical
morphology all avoid the equivalent library one-liner). OpenCV is used
only for I/O and as a primitive inside otherwise-manual algorithms
(e.g. `cv2.Sobel`/`cv2.filter2D`), never as the detector/transform
itself, except where noted below.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

Then populate `Data/` -- see [`Data/README.md`](Data/README.md) for
what each item needs and where to get it (most of it isn't tracked in
this repo; see "About the data" below).

Run any script directly, e.g.:

```bash
python src/item01_fft_lowpass_quicksort.py
python src/item06_pca_landsat.py
python src/item07_sift.py --image1 path/to/a.jpg --image2 path/to/b.jpg
```

Every script resolves its inputs through `src/common/paths.py`
(default: `<repo_root>/Data/`, overridable via the `AIP_DATA_DIR`
environment variable), so they work from any machine/OS without
editing hardcoded paths.

## Items

| Item | Script(s) | What it does |
|---|---|---|
| 1 | `item01_fft_lowpass_quicksort.py` | 2D FFT of a Landsat-9 band, Gaussian low-pass filtering, inverse FFT, and a recursive Quicksort. |
| 2 | `item02_band_statistics.py` | Histogram, skewness, Histogram Flatness Measure, kurtosis, Histogram Spreadness, pairwise band covariance/correlation, scatter plots, brightness/contrast adjustment. |
| 3 | `item03_01..07_*_basis.py` | 8x8 discrete basis-function images for Fourier, Hartley, DCT, DST, Walsh-Hadamard, Haar, and a generic (Daubechies-2) wavelet transform. |
| 4 | `item04_01_geometric_correction_2d.py`, `item04_02_geometric_correction_3d.py` | SPOT image geometric correction via Conformal/Affine/Polynomial(deg 2 & 3)/Projective (2D) and Affine/Global-Polynomial/DLT (3D, using a DEM for elevation); 67/33 GCP/ICP split, RMSE accuracy per model, nearest-neighbor and bilinear resampling. |
| 5 | `item05_01_hough_lines.py`, `item05_02_probabilistic_hough_lines.py` | Standard and probabilistic Hough transforms for line detection in the SPOT image. |
| 6 | `item06_pca_landsat.py` | PCA on Landsat-9 bands 1-6, producing PC1-PC6. |
| 7 | `item07_sift.py` | SIFT from scratch: Gaussian/DoG pyramids, extrema detection, orientation histograms, 128-D descriptors, ratio-test matching. |
| 8 | `item08_log_edge_detection.py` | Laplacian of Gaussian edge detection via zero-crossing. |
| 9 | `item09_dog_edge_detection.py` | Difference of Gaussians edge detection via zero-crossing. |
| 10 | `item10_canny_edge_detection.py` | Canny: Gaussian smoothing, Sobel gradients, non-max suppression, double-threshold + hysteresis edge linking. |
| 11 | `item11_01_kmeans_clustering.py`, `item11_02_isodata_clustering.py` | K-Means color quantization and ISODATA (split/merge) clustering. |
| 12 | `item12_slic_superpixels.py` | SLIC superpixel segmentation. |
| 13 | `item13_01..05_*.py` | Binary dilation, erosion, opening, closing, and ternary Hit-or-Miss (corner detection). |

## About the data

`Data/` is intentionally excluded from version control:

- The Landsat-9/SPOT/DEM rasters are large binaries better fetched
  from their public sources than duplicated in git history.
- One test image is a personal photo, not a redistributable asset.
- The Eiffel Tower pair the assignment suggests for item 7 isn't
  bundled at all -- supply your own image pair.

See [`Data/README.md`](Data/README.md) for exact filenames and
sources. The original Farsi assignment briefs are likewise not
included here (course material).

## Notes on things that were fixed

This is a cleaned-up version of the original coursework. Besides
restructuring (one script per item/sub-item, shared path resolution,
`main()` entry points, docstrings), the following correctness issues
were fixed relative to the original scripts:

- **Item 3**: sub-item 7 (a generic wavelet transform, distinct from
  Haar) was missing entirely; added using a Daubechies-2 basis.
- **Item 4**: the GCP/ICP split was a hardcoded ~78/22 split instead
  of the required 67/33 (now a seeded, reproducible random split); a
  copy-paste bug fed the wrong coordinate array into the conformal
  model's GCP-fit RMSE calculation, making that number meaningless.
- **Item 5**: `item05_02` built a correct manual probabilistic Hough
  transform but then called `cv2.HoughLinesP` instead of it -- now it
  actually runs the manual implementation. The manual O(edges x angles)
  Python loop is impractical at the SPOT image's native 6000x6000
  resolution (>700M inner-loop iterations); `main()` downscales the
  image by a `scale_factor` (default `0.1`) before running it -- at
  `0.25` a full run exceeded 3 minutes, at `0.1` it takes ~30s. Pass a
  larger `scale_factor` for more detail at the cost of runtime.
- **Item 6**: the PC4-PC6 plot titles all incorrectly read "Principal
  Component 3" (copy-paste); now labeled correctly.
- **Item 9**: converting an already-grayscale array with
  `cv2.COLOR_BGR2RGB` raised an OpenCV assertion (that conversion
  needs 3 channels); removed the erroneous conversions.
- **Item 10**: double-thresholding classified pixels as weak/strong
  but the function returned the raw post-NMS magnitude, so hysteresis
  edge-linking -- the step that makes Canny "Canny" -- never actually
  ran. Added the missing hysteresis (8-connected flood-fill from
  strong edges through weak edges) and return a proper binary edge map.
- All hardcoded, OS-specific, and simply-wrong file paths (mixes of
  `V1\Data\...`, `V2\Data\...`, `Projects/V2/Data/...`) were replaced
  with `common.paths.data_path()`.
- **Item 2**: the brightness/contrast comparison grid mislabeled bands
  2/3/4 as "Band 1/2/3" (an off-by-one against the actual file list);
  now labeled correctly.

Some scripts within an item import helpers from a sibling script in
the same item (`item04_02` from `item04_01`; `item13_03`/`item13_04`
from `item13_01`/`item13_02`) instead of duplicating them -- run them
from within the repo (e.g. `python src/item04_02_....py`), not copied
out in isolation.

## Known runtime characteristics

A few scripts implement their core operation as nested Python loops
(no vectorization) because the assignment specifically asks for a
from-scratch implementation. On the bundled/expected image sizes
these complete in seconds to low minutes on a normal laptop; if you
substitute much larger images, expect item08-10 (LoG/DoG/Canny),
item11 (K-Means), and item12 (SLIC) to slow down roughly with pixel
count, and item05_02's manual Hough accumulator to slow down with
edge-pixel count -- downscale the input first if that becomes a
problem, the way `item05_02` already does by default.
