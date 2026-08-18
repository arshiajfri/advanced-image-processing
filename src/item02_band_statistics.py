"""Item 2: Landsat-9 band statistics.

Computes a standard suite of first- through fourth-order image
statistics manually (i.e. from their defining formulas rather than a
library call such as ``scipy.stats.skew``), for a single band and
across multiple bands:

    - On band 5: histogram, skewness, Histogram Flatness Measure
      (HFM), kurtosis, Histogram Spreadness (HS), variance/std
      (item 2.8, optional).
    - Across bands 3/4/5: pairwise covariance and correlation
      matrices, and pairwise scatter plots in feature space
      (item 2.9, optional).
    - On bands 2/3/4: linear brightness and contrast adjustment
      (items 2.10/2.11, optional).
"""

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from common.paths import data_path

BAND_FILES = ["B2.TIF", "B3.TIF", "B4.TIF", "B5.TIF"]
BIT_DEPTH = 14  # Landsat-9 Collection 2 Level-1/2 products are 14-bit.
MAX_DN = 2**BIT_DEPTH - 1


def read_raster_band(image_path):
    """Read the first band of a raster image as a 2D NumPy array.

    Args:
        image_path: Path to a GDAL-readable raster (e.g. a GeoTIFF).

    Returns:
        A 2D array of raw digital-number (DN) pixel values.
    """
    with rasterio.open(image_path) as dataset:
        return dataset.read(1)


def plot_histogram(image, title="Histogram of Pixel Intensities"):
    """Plot a 256-bin intensity histogram of an image.

    Args:
        image: 2D (or higher-D) array of pixel values; flattened internally.
        title: Plot title.
    """
    plt.figure(figsize=(10, 6))
    plt.hist(image.ravel(), bins=256, color="dodgerblue", alpha=0.75, edgecolor="black", linewidth=1.2)
    plt.xlabel("Pixel Intensity", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()


def compute_skewness(image):
    """Compute Pearson's (Fisher) moment coefficient of skewness (item 2.2).

    skewness = E[(X - mu)^3] / sigma^3

    A value of 0 indicates a symmetric intensity distribution; positive
    values indicate a longer tail toward brighter DNs, negative values
    a longer tail toward darker DNs.

    Args:
        image: Array of pixel values (any shape; flattened internally).

    Returns:
        The scalar skewness coefficient.
    """
    pixels = image.ravel()
    n = len(pixels)
    mean = np.sum(pixels) / n
    std_dev = np.sqrt(np.sum((pixels - mean) ** 2) / n)
    return (np.sum((pixels - mean) ** 3) / n) / std_dev**3


def compute_hfm(image, bit_depth=BIT_DEPTH):
    """Compute the Histogram Flatness Measure (item 2.3).

    HFM = geometric_mean(histogram bin counts) / arithmetic_mean(histogram bin counts)

    HFM approaches 1 for a perfectly flat (uniform) histogram -- every
    intensity equally represented -- and approaches 0 as the histogram
    becomes more peaked/concentrated, since the geometric mean is
    disproportionately pulled down by near-empty bins.

    Args:
        image: Array of pixel values.
        bit_depth: Radiometric bit depth of the sensor, used to size
            the histogram to the full DN range (2**bit_depth bins).

    Returns:
        The scalar HFM value in [0, 1].
    """
    histogram, _ = np.histogram(image, bins=2**bit_depth, range=(0, 2**bit_depth - 1))
    non_zero_bins = histogram[histogram > 0]  # log(0) is undefined; exclude empty bins.

    geometric_mean = np.exp(np.mean(np.log(non_zero_bins))) if len(non_zero_bins) > 0 else 0
    arithmetic_mean = np.mean(histogram)
    return geometric_mean / arithmetic_mean if arithmetic_mean != 0 else 0


def compute_kurtosis(image):
    """Compute excess kurtosis (item 2.4).

    excess_kurtosis = E[(X - mu)^4] / sigma^4 - 3

    The "-3" normalizes against a Gaussian distribution's kurtosis of
    3, so 0 indicates Gaussian-like tail weight, positive values
    indicate heavier tails / a more peaked distribution than Gaussian
    (leptokurtic), and negative values indicate lighter tails
    (platykurtic).

    Args:
        image: Array of pixel values.

    Returns:
        The scalar excess-kurtosis coefficient.
    """
    pixels = image.ravel()
    n = len(pixels)
    mean = np.sum(pixels) / n
    std_dev = np.sqrt(np.sum((pixels - mean) ** 2) / n)
    fourth_moment = np.sum((pixels - mean) ** 4) / n
    return fourth_moment / (std_dev**4) - 3


def compute_histogram_spread(image, bit_depth=BIT_DEPTH):
    """Compute Histogram Spreadness (item 2.5): the normalized interquartile range.

    HS = (Q3 - Q1) / (max_DN - min_DN)

    Args:
        image: Array of pixel values.
        bit_depth: Radiometric bit depth, used both to bin the
            histogram and to normalize by the full DN range.

    Returns:
        The scalar HS value in [0, 1] -- larger means intensities are
        more spread across the available dynamic range.
    """
    histogram, bin_edges = np.histogram(image, bins=2**bit_depth, range=(0, 2**bit_depth - 1))
    cumulative_histogram = np.cumsum(histogram) / np.sum(histogram)

    q1_index = np.searchsorted(cumulative_histogram, 0.25)
    q3_index = np.searchsorted(cumulative_histogram, 0.75)
    q1, q3 = bin_edges[q1_index], bin_edges[q3_index]

    pixel_range = 2**bit_depth - 1
    return (q3 - q1) / pixel_range


def compute_covariance(image_x, image_y):
    """Compute the (Bessel-corrected, N-1) covariance between two co-registered bands.

    Args:
        image_x: First band, as a 2D array.
        image_y: Second band, same shape as ``image_x``.

    Returns:
        The scalar sample covariance Cov(X, Y).
    """
    mean_x, mean_y = np.mean(image_x), np.mean(image_y)
    return np.sum((image_x - mean_x) * (image_y - mean_y)) / (image_x.size - 1)


def compute_standard_deviation(band):
    """Compute the population standard deviation of a band.

    Args:
        band: Array of pixel values.

    Returns:
        The scalar standard deviation.
    """
    mean = np.mean(band)
    return np.sqrt(np.sum((band - mean) ** 2) / band.size)


def compute_covariance_matrix(bands):
    """Build the full pairwise covariance matrix across a list of bands (item 2.6).

    Args:
        bands: List of 2D arrays, one per band, all co-registered
            (same shape, same pixel grid).

    Returns:
        A square array of shape (len(bands), len(bands)) where entry
        [i, j] is Cov(bands[i], bands[j]).
    """
    num_bands = len(bands)
    matrix = np.zeros((num_bands, num_bands))
    for i in range(num_bands):
        for j in range(num_bands):
            matrix[i, j] = compute_covariance(bands[i], bands[j])
    return matrix


def compute_correlation_coefficient(image_x, image_y):
    """Compute the Pearson correlation coefficient between two bands.

    corr(X, Y) = Cov(X, Y) / (std(X) * std(Y))

    Args:
        image_x: First band.
        image_y: Second band, same shape.

    Returns:
        The scalar correlation coefficient in [-1, 1].
    """
    covariance = compute_covariance(image_x, image_y)
    std_dev_x = compute_standard_deviation(image_x)
    std_dev_y = compute_standard_deviation(image_y)
    return covariance / (std_dev_x * std_dev_y)


def compute_correlation_matrix(bands):
    """Build the full pairwise correlation matrix across a list of bands (item 2.7).

    Args:
        bands: List of 2D arrays, one per band, all co-registered.

    Returns:
        A square array of shape (len(bands), len(bands)); the
        diagonal is exactly 1.0 by construction (each band correlated
        with itself), off-diagonal entries are symmetric.
    """
    num_bands = len(bands)
    matrix = np.eye(num_bands)
    for i in range(num_bands):
        for j in range(i + 1, num_bands):
            corr = compute_correlation_coefficient(bands[i], bands[j])
            matrix[i, j] = matrix[j, i] = corr
    return matrix


def plot_feature_space(image_x, image_y, label_x, label_y):
    """Scatter-plot two co-registered bands against each other in feature space (item 2.9).

    Args:
        image_x: Band to plot on the x-axis.
        image_y: Band to plot on the y-axis, same shape.
        label_x: Band number/label for the x-axis title.
        label_y: Band number/label for the y-axis title.
    """
    x, y = image_x.ravel(), image_y.ravel()
    valid_mask = (x > 0) & (y > 0)  # Exclude no-data / masked-out pixels (DN == 0).
    x, y = x[valid_mask], y[valid_mask]

    plt.figure(figsize=(8, 8))
    plt.scatter(x, y, s=10, c="mediumseagreen", alpha=0.6, edgecolor="k", linewidth=0.5)
    plt.title(f"Feature Space: Band {label_x} vs Band {label_y}", fontsize=14, fontweight="bold")
    plt.xlabel(f"Band {label_x} Intensity", fontsize=12)
    plt.ylabel(f"Band {label_y} Intensity", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


def adjust_brightness(img, brightness, max_dn=MAX_DN):
    """Apply a simple additive brightness adjustment (item 2.10).

    Args:
        img: Array of pixel values.
        brightness: Signed DN offset added to every pixel.
        max_dn: Maximum valid DN for the sensor's bit depth, used to
            clip the result into range.

    Returns:
        The brightness-adjusted array, clipped to [0, max_dn] and
        cast to uint16.
    """
    return np.clip(img + brightness, 0, max_dn).astype(np.uint16)


def adjust_contrast(img, contrast, max_dn=MAX_DN):
    """Apply a linear contrast adjustment pivoted about mid-gray (item 2.11).

    Uses the standard "contrast correction factor" formulation
    (as popularized for 8-bit imagery, generalized here to the
    sensor's full bit depth):

        F = 259 * (contrast + 255) / (255 * (259 - contrast))
        output = F * (input - mid_gray) + mid_gray

    ``contrast`` in (-255, 255): positive values steepen the
    input/output curve about mid-gray (more contrast), negative
    values flatten it (less contrast).

    Args:
        img: Array of pixel values.
        contrast: Contrast adjustment parameter, conventionally in
            (-255, 255).
        max_dn: Maximum valid DN, used both to locate mid-gray and to
            clip the result into range.

    Returns:
        The contrast-adjusted array, clipped to [0, max_dn] and cast
        to uint16.
    """
    f = (259 * (contrast + 255)) / (255 * (259 - contrast))
    mid_gray = max_dn // 2
    adjusted = f * (img - mid_gray) + mid_gray
    return np.clip(adjusted, 0, max_dn).astype(np.uint16)


def main():
    image_paths = [data_path("Landsat-9", name) for name in BAND_FILES]
    band3, band4, band5 = (read_raster_band(p) for p in image_paths[1:])

    plot_histogram(band5, title="Histogram of Band 5")
    print("=" * 50)
    print("Statistical Metrics for Band 5:")
    print(f"Skewness: {compute_skewness(band5):.4f}")
    print(f"Histogram Flatness Metric (HFM): {compute_hfm(band5):.4f}")
    print(f"Kurtosis: {compute_kurtosis(band5):.4f}")
    print(f"Histogram Spreadness (HS): {compute_histogram_spread(band5):.4f}")
    print(f"Variance of Band 5: {compute_standard_deviation(band5)**2:.4f}")
    print(f"STD of Band 5: {compute_standard_deviation(band5):.4f}")
    print("=" * 50)

    bands_345 = [band3, band4, band5]
    print("\nCovariance Matrix (bands 3, 4, 5):")
    print(np.array2string(compute_covariance_matrix(bands_345), precision=4, suppress_small=True))

    print("\nCorrelation Matrix (bands 3, 4, 5):")
    print(np.array2string(compute_correlation_matrix(bands_345), precision=4, suppress_small=True))

    plot_feature_space(band3, band4, 3, 4)
    plot_feature_space(band3, band5, 3, 5)
    plot_feature_space(band4, band5, 4, 5)

    brightness, contrast = 100, 10
    rgb_paths = image_paths[:-1]  # bands 2, 3, 4

    fig, axes = plt.subplots(len(rgb_paths), 3, figsize=(15, 12))
    fig.suptitle("Image Adjustments: Original, Brightness, Contrast", fontsize=16, fontweight="bold", y=1.02)

    for idx, path in enumerate(rgb_paths):
        original_band = read_raster_band(path)
        bright_band = adjust_brightness(original_band, brightness)
        contrast_band = adjust_contrast(original_band, contrast)

        axes[idx, 0].imshow(original_band, cmap="gray")
        axes[idx, 0].set_title(f"Band {idx + 2} - Original", fontsize=12)
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(bright_band, cmap="gray")
        axes[idx, 1].set_title(f"Band {idx + 2} - Brightness Adjusted", fontsize=12)
        axes[idx, 1].axis("off")

        axes[idx, 2].imshow(contrast_band, cmap="gray")
        axes[idx, 2].set_title(f"Band {idx + 2} - Contrast Adjusted", fontsize=12)
        axes[idx, 2].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
