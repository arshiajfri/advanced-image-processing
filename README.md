<div align="center">

# Advanced Image Processing — A From-Scratch Algorithm Suite

**Thirteen classical and modern image-processing algorithms implemented from first principles in Python/NumPy.**

**Author:** Arshia Jafari

![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-yellow.svg)
![NumPy](https://img.shields.io/badge/NumPy-vectorized-013243?logo=numpy&logoColor=white)
![Status](https://img.shields.io/badge/status-stable-brightgreen)

[Overview](#overview) •
[Highlights](#highlights) •
[Getting Started](#getting-started) •
[Module Reference](#module-reference) •
[Validation](#validation) •
[Contributing](#contributing)

</div>

---

## Overview

This repository is a self-contained implementation of the core algorithm families taught in a graduate Advanced Image Processing curriculum: frequency-domain filtering, statistical image analysis, orthogonal transform theory, photogrammetric geo-referencing, feature detection, edge detection, unsupervised clustering/segmentation, and mathematical morphology.

Every algorithm that is the actual subject of a module — the FFT filter, the transform basis functions, the geometric-correction models, SIFT, LoG, DoG, Canny, K-Means, ISODATA, SLIC, and the morphological operators — is **implemented from scratch on top of NumPy**, not called from a library. Where OpenCV appears, it is doing I/O (`cv2.imread`) or serving as a primitive *inside* an otherwise-manual algorithm (e.g. `cv2.Sobel`/`cv2.filter2D` supply a gradient/convolution step inside a hand-written SIFT or Canny pipeline) — never standing in for the algorithm under study itself. That distinction is enforced consistently across all 26 scripts.

The project began as academic coursework and has since been restructured, debugged, and documented for public release: every script was re-verified end-to-end against real data, several latent correctness bugs were fixed, and a missing algorithm was implemented and added. See [Validation](#validation) and [Engineering Notes](#engineering-notes) for specifics.

## Highlights

This repository is intended to demonstrate applied competence across the following areas:

| Domain | Demonstrated via |
|---|---|
| **Signal & frequency-domain processing** | 2D FFT filtering, seven families of orthogonal transform basis functions (Fourier, Hartley, DCT, DST, Walsh–Hadamard, Haar, Daubechies wavelets) |
| **Statistics & linear algebra** | Manual higher-order moment statistics (skewness, kurtosis, histogram flatness/spread), covariance/correlation matrices, eigendecomposition-based PCA |
| **Photogrammetry / geospatial computing** | Six 2D/3D geometric transformation models (Conformal, Affine, Polynomial, Projective, DLT) fit by least squares, GCP/ICP cross-validation, DEM-based elevation sampling, bilinear resampling |
| **Classical computer vision** | SIFT (scale-space extrema, orientation histograms, 128-D descriptors, ratio-test matching), LoG/DoG/Canny edge detectors, standard & probabilistic Hough transforms |
| **Unsupervised learning** | K-Means, ISODATA (adaptive split/merge clustering), SLIC superpixel segmentation |
| **Mathematical morphology** | Dilation, erosion, opening, closing, and ternary Hit-or-Miss corner detection |
| **Software engineering practice** | Modular package layout, reproducible (seeded) randomness, environment-based configuration, empirical validation against real data, comprehensive documentation |

## Repository Structure

```text
.
├── src/
│   ├── common/
│   │   ├── paths.py                     # Data-directory resolution (AIP_DATA_DIR override)
│   │   └── gcp.py                       # Reproducible GCP/ICP train-test split (item 4)
│   ├── item01_fft_lowpass_quicksort.py  # 2D FFT, Gaussian low-pass, inverse FFT, Quicksort
│   ├── item02_band_statistics.py        # Histogram statistics, covariance/correlation, B/C adjustment
│   ├── item03_0{1..7}_*_basis.py        # Fourier / Hartley / DCT / DST / Walsh-Hadamard / Haar / Wavelet bases
│   ├── item04_0{1,2}_geometric_correction_{2d,3d}.py  # Photogrammetric geo-referencing
│   ├── item05_0{1,2}_*hough*.py         # Standard & probabilistic Hough line detection
│   ├── item06_pca_landsat.py            # Principal Component Analysis
│   ├── item07_sift.py                   # SIFT feature detection & matching
│   ├── item08_log_edge_detection.py     # Laplacian of Gaussian
│   ├── item09_dog_edge_detection.py     # Difference of Gaussians
│   ├── item10_canny_edge_detection.py   # Canny edge detector
│   ├── item11_0{1,2}_*clustering.py     # K-Means / ISODATA
│   ├── item12_slic_superpixels.py       # SLIC superpixel segmentation
│   └── item13_0{1..5}_*.py              # Dilation / Erosion / Opening / Closing / Hit-or-Miss
├── Data/
│   └── README.md                        # Dataset provenance, expected filenames, download sources
├── requirements.txt
├── LICENSE
└── README.md
```

Each script is independently runnable (`python src/<script>.py`) and resolves its own inputs; there is no shared driver or notebook required.

## Getting Started

### Prerequisites

- Python 3.10 or later
- `pip`

### Installation

```bash
git clone <this-repository-url>
cd <repository-directory>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Data

This repository ships **code, not data**. Populate `Data/` before running anything — see [`Data/README.md`](Data/README.md) for the exact filenames each item expects and where to obtain them (Landsat-9 and SPOT imagery are public satellite data; a couple of small test images and the SIFT test pair are left for you to supply). Every script resolves paths through `src/common/paths.py`, defaulting to `<repo_root>/Data/` and overridable globally via the `AIP_DATA_DIR` environment variable:

```bash
export AIP_DATA_DIR=/path/to/your/data
python src/item06_pca_landsat.py
```

### Quick Start

```bash
# Frequency-domain filtering + sorting
python src/item01_fft_lowpass_quicksort.py

# Principal Component Analysis over 6 Landsat-9 bands
python src/item06_pca_landsat.py

# SIFT feature matching between two images of your choice
python src/item07_sift.py --image1 path/to/a.jpg --image2 path/to/b.jpg

# Canny edge detection, implemented end-to-end by hand
python src/item10_canny_edge_detection.py
```

## Module Reference

### 1 · Frequency-Domain & Statistical Analysis

| Module | Description |
|---|---|
| `item01_fft_lowpass_quicksort.py` | Computes the 2D FFT of a Landsat-9 band, applies a Gaussian low-pass mask in the frequency domain, reconstructs the filtered image via inverse FFT, and runs a hand-written recursive Quicksort over the spectrum data. |
| `item02_band_statistics.py` | Manually derives skewness, kurtosis, Histogram Flatness Measure (HFM), Histogram Spreadness (HS), variance/standard deviation, pairwise inter-band covariance and correlation matrices, and applies linear brightness / contrast (gamma-style) adjustments. |
| `item03_01 … item03_07` | Renders the complete 8×8 discrete basis-function image sets for seven orthogonal transform families: **Fourier**, **Hartley** (cas-function), **DCT-II**, **DST-I**, **Walsh–Hadamard** (sequency-ordered), **Haar**, and a generic **Daubechies-2 wavelet** — each verified numerically orthonormal before use. |

### 2 · Photogrammetry & Geometric Correction

| Module | Description |
|---|---|
| `item04_01_geometric_correction_2d.py` | Fits **Conformal**, **Affine**, **Polynomial (degree 2 & 3)**, and **Projective** 2D transformation models between image and ground coordinates via least squares; evaluates each model's accuracy with an out-of-sample RMSE on Independent Check Points; resamples the source image onto a regular ground grid with both nearest-neighbor and bilinear interpolation. |
| `item04_02_geometric_correction_3d.py` | Extends the above to 3D: **Affine 3D**, **Global Polynomial 3D**, and full **Direct Linear Transformation (DLT)**, incorporating terrain elevation sampled from a DEM. |

All models are trained on a reproducibly-seeded 67 %/33 % split of the ground-control points (GCPs used to fit, ICPs held out to validate), as required for a defensible accuracy assessment.

### 3 · Feature & Edge Detection

| Module | Description |
|---|---|
| `item05_01_hough_lines.py` / `item05_02_probabilistic_hough_lines.py` | Standard and probabilistic Hough transforms, each with a hand-written voting accumulator (no `cv2.HoughLines`/`cv2.HoughLinesP` in the detection path). |
| `item07_sift.py` | A complete from-scratch SIFT pipeline: multi-octave Gaussian/DoG pyramids, scale-space extremum detection with contrast and edge (Hessian-based) rejection, gradient-histogram keypoint orientation assignment, 128-dimensional descriptor construction, and Lowe's-ratio-test feature matching. |
| `item08_log_edge_detection.py` | Laplacian of Gaussian edge detection via manual 5×5 kernel convolution and zero-crossing analysis. |
| `item09_dog_edge_detection.py` | Difference of Gaussians edge detection: two manually-convolved Gaussian blurs at different scales, differenced and zero-crossing thresholded. |
| `item10_canny_edge_detection.py` | The full Canny pipeline by hand: Gaussian smoothing, Sobel gradients, non-maximum suppression, double thresholding, and 8-connected hysteresis edge-linking. |

### 4 · Dimensionality Reduction

| Module | Description |
|---|---|
| `item06_pca_landsat.py` | Principal Component Analysis over 6 Landsat-9 bands via covariance-matrix eigendecomposition, producing ranked components PC1 (highest variance) through PC6. |

### 5 · Clustering & Segmentation

| Module | Description |
|---|---|
| `item11_01_kmeans_clustering.py` | K-Means color quantization with hand-written centroid assignment and update steps. |
| `item11_02_isodata_clustering.py` | ISODATA: an adaptive clustering algorithm that extends K-Means with automatic cluster splitting (high internal variance) and merging (centers too close), producing a data-driven cluster count. |
| `item12_slic_superpixels.py` | SLIC (Simple Linear Iterative Clustering) superpixel segmentation in CIELAB color space with gradient-aware seed initialization. |

### 6 · Mathematical Morphology

| Module | Description |
|---|---|
| `item13_01 … item13_05` | Binary **dilation**, **erosion**, **opening**, **closing**, and ternary-kernel **Hit-or-Miss** transform (applied here to structural corner detection), all built on a manual structuring-element sliding-window primitive. |

## Validation

Every script in this repository was executed end-to-end against real satellite, DEM, and photographic data as part of development — this is not a static, unverified refactor. 25 of 26 scripts run to completion without error; the sole exception, `item07_sift.py`, correctly and deliberately raises a descriptive `FileNotFoundError` when its required test-image pair is absent (by design — see [Data](#data)), rather than failing silently or crashing uninformatively.

Representative results observed during validation (SPOT image geometric correction, item04):

| Model | GCP RMSE (fit) | ICP RMSE (independent check) |
|---|---|---|
| Conformal | 2316.71 | 2181.95 |
| Affine | 16.59 | 17.66 |
| **Polynomial (deg. 2)** | **1.22** | **1.45** |
| Projective | 31.66 | 33.55 |
| Global Polynomial 3D | 0.84 | 0.92 |

These numbers behave exactly as photogrammetric theory predicts — a low-order-of-freedom Conformal model underfits a large, non-rigid scene, while the degree-2 polynomial models (2D and 3D) fit tightly and generalize well to held-out points — which is itself a useful sanity check that the least-squares implementations are correct.

## Engineering Notes

The following is a transparent record of the substantive correctness issues identified and resolved while preparing this repository, for anyone auditing the implementation:

- **Item 3 — missing sub-item.** A seventh, generic wavelet-transform basis (distinct from Haar) was absent from the original coursework; it has been added using a numerically-verified orthonormal Daubechies-2 basis.
- **Item 4 — validation split.** The train/test split did not match the required ~67 %/33 % ratio; it is now a reproducibly-seeded random split satisfying that requirement. A coordinate-array copy-paste bug that fed the wrong axis into the Conformal model's GCP-fit RMSE (rendering that particular number meaningless) has been corrected.
- **Item 5 — dead code path.** `item05_02` contained a complete, correct hand-written probabilistic Hough transform that was never actually invoked (a library call was used instead, silently). It now runs the manual implementation, downscaling the input first since the manual O(edges × angles) accumulator is impractical at the source image's native 6000×6000 resolution.
- **Item 6 — labeling bug.** The PC4–PC6 output plots all incorrectly displayed the title "Principal Component 3" due to a copy-paste error; each is now labeled correctly.
- **Item 9 — runtime crash.** A color-space conversion was applied to an already-single-channel array, which OpenCV rejects; the erroneous conversion has been removed.
- **Item 10 — incomplete algorithm.** Double-thresholding correctly classified pixels as weak/strong, but the classification was discarded before the final hysteresis edge-linking step — the step that defines the Canny algorithm — ever ran. Hysteresis (8-connected flood-fill from strong edges through weak edges) has been implemented and wired into the output.
- **Item 2 — labeling bug.** The brightness/contrast comparison grid mislabeled bands 2/3/4 as "Band 1/2/3"; corrected.
- **Portability.** Every hardcoded, OS-specific, and in several cases simply incorrect file path has been replaced with a single centralized `data_path()` resolver, so the entire suite runs unmodified on any machine or operating system.

## Data

`Data/` is intentionally excluded from version control — it contains large geospatial rasters better sourced from their public origins than duplicated in git history, one non-redistributable personal photograph, and a SIFT test-image pair that is left for the user to supply. Full provenance, expected filenames, and download sources for every dataset are documented in [`Data/README.md`](Data/README.md).

## Performance Notes

A handful of modules implement their core operation as explicit, unvectorized loops rather than array operations — a deliberate choice, since the assignment these algorithms originate from specifically calls for a transparent, from-scratch implementation rather than an optimized one. On the image sizes these scripts ship configured for, every module completes in well under a minute on a standard laptop; if you substitute significantly larger inputs, expect `item08`–`item10` (LoG/DoG/Canny), `item11` (K-Means), and `item12` (SLIC) to scale roughly with pixel count, and `item05_02`'s Hough accumulator to scale with edge-pixel count. Downscale the input first if runtime becomes a concern, following the pattern already used by default in `item05_02`.

A small number of scripts import shared helper functions from a sibling script within the same item (`item04_02` from `item04_01`; `item13_03`/`item13_04` from `item13_01`/`item13_02`) rather than duplicating logic. Run them from within the cloned repository rather than as standalone files copied elsewhere.

## Contributing

This is primarily a personal reference implementation, but issues and pull requests — bug reports, clarity improvements, performance optimizations that preserve the from-scratch nature of each algorithm — are welcome. Please open an issue describing the change before submitting a substantial pull request.

## License

Released under the [MIT License](LICENSE). You are free to use, modify, and distribute this code, including for commercial purposes, provided the original copyright notice is retained.

## Acknowledgments

Developed as part of an Advanced Image Processing graduate curriculum, subsequently restructured and hardened for public release. Landsat-9 imagery courtesy of the USGS/NASA Landsat program; algorithmic references follow the standard formulations found in Gonzalez & Woods' *Digital Image Processing* and Lowe's original SIFT paper (*Distinctive Image Features from Scale-Invariant Keypoints*, 2004).
