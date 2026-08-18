"""Item 2: Landsat-9 band statistics.

On band 5: histogram, skewness, Histogram Flatness Measure (HFM),
kurtosis, Histogram Spreadness (HS), variance/std (2.8, optional).
Across bands 3/4/5: pairwise covariance and correlation matrices, and
pairwise scatter plots (2.9, optional).
On bands 2/3/4: brightness and contrast adjustment (2.10/2.11, optional).
"""

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from common.paths import data_path

BAND_FILES = ["B2.TIF", "B3.TIF", "B4.TIF", "B5.TIF"]
BIT_DEPTH = 14  # Landsat-9 Collection 2 Level-1/2 products are 14-bit.
MAX_DN = 2**BIT_DEPTH - 1


def read_raster_band(image_path):
    """Read the first band of a raster image as a 2D array."""
    with rasterio.open(image_path) as dataset:
        return dataset.read(1)


def plot_histogram(image, title="Histogram of Pixel Intensities"):
    plt.figure(figsize=(10, 6))
    plt.hist(image.ravel(), bins=256, color="dodgerblue", alpha=0.75, edgecolor="black", linewidth=1.2)
    plt.xlabel("Pixel Intensity", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()


def compute_skewness(image):
    """Skewness coefficient, computed manually (item 2.2)."""
    pixels = image.ravel()
    n = len(pixels)
    mean = np.sum(pixels) / n
    std_dev = np.sqrt(np.sum((pixels - mean) ** 2) / n)
    return (np.sum((pixels - mean) ** 3) / n) / std_dev**3


def compute_hfm(image, bit_depth=BIT_DEPTH):
    """Histogram Flatness Measure: geometric mean / arithmetic mean of bin counts (item 2.3)."""
    histogram, _ = np.histogram(image, bins=2**bit_depth, range=(0, 2**bit_depth - 1))
    non_zero_bins = histogram[histogram > 0]

    geometric_mean = np.exp(np.mean(np.log(non_zero_bins))) if len(non_zero_bins) > 0 else 0
    arithmetic_mean = np.mean(histogram)
    return geometric_mean / arithmetic_mean if arithmetic_mean != 0 else 0


def compute_kurtosis(image):
    """Excess kurtosis, computed manually (item 2.4)."""
    pixels = image.ravel()
    n = len(pixels)
    mean = np.sum(pixels) / n
    std_dev = np.sqrt(np.sum((pixels - mean) ** 2) / n)
    fourth_moment = np.sum((pixels - mean) ** 4) / n
    return fourth_moment / (std_dev**4) - 3


def compute_histogram_spread(image, bit_depth=BIT_DEPTH):
    """Histogram Spreadness: interquartile range normalized by the DN range (item 2.5)."""
    histogram, bin_edges = np.histogram(image, bins=2**bit_depth, range=(0, 2**bit_depth - 1))
    cumulative_histogram = np.cumsum(histogram) / np.sum(histogram)

    q1_index = np.searchsorted(cumulative_histogram, 0.25)
    q3_index = np.searchsorted(cumulative_histogram, 0.75)
    q1, q3 = bin_edges[q1_index], bin_edges[q3_index]

    pixel_range = 2**bit_depth - 1
    return (q3 - q1) / pixel_range


def compute_covariance(image_x, image_y):
    mean_x, mean_y = np.mean(image_x), np.mean(image_y)
    return np.sum((image_x - mean_x) * (image_y - mean_y)) / (image_x.size - 1)


def compute_standard_deviation(band):
    mean = np.mean(band)
    return np.sqrt(np.sum((band - mean) ** 2) / band.size)


def compute_covariance_matrix(bands):
    """Pairwise covariance matrix across a list of bands (item 2.6)."""
    num_bands = len(bands)
    matrix = np.zeros((num_bands, num_bands))
    for i in range(num_bands):
        for j in range(num_bands):
            matrix[i, j] = compute_covariance(bands[i], bands[j])
    return matrix


def compute_correlation_coefficient(image_x, image_y):
    covariance = compute_covariance(image_x, image_y)
    std_dev_x = compute_standard_deviation(image_x)
    std_dev_y = compute_standard_deviation(image_y)
    return covariance / (std_dev_x * std_dev_y)


def compute_correlation_matrix(bands):
    """Pairwise correlation matrix across a list of bands (item 2.7)."""
    num_bands = len(bands)
    matrix = np.eye(num_bands)
    for i in range(num_bands):
        for j in range(i + 1, num_bands):
            corr = compute_correlation_coefficient(bands[i], bands[j])
            matrix[i, j] = matrix[j, i] = corr
    return matrix


def plot_feature_space(image_x, image_y, label_x, label_y):
    x, y = image_x.ravel(), image_y.ravel()
    valid_mask = (x > 0) & (y > 0)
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
    return np.clip(img + brightness, 0, max_dn).astype(np.uint16)


def adjust_contrast(img, contrast, max_dn=MAX_DN):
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
