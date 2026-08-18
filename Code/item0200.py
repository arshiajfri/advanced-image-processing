import numpy as np
import rasterio
import matplotlib.pyplot as plt

def read_raster_band(image_path):
    """
    Reads a single band from a raster image.
    :param image_path: Path to the raster image file.
    :return: Numpy array of the image band.
    """
    with rasterio.open(image_path) as dataset:
        band = dataset.read(1)  # Read the first band (grayscale)
    return band

def plot_histogram(image, title="Histogram of Pixel Intensities"):
    """
    Computes and plots the histogram of an image.
    :param image: Numpy array representing the image.
    :param title: Title of the histogram plot.
    """
    plt.figure(figsize=(10, 6))
    plt.hist(image.ravel(), bins=256, color='dodgerblue', alpha=0.75, edgecolor='black', linewidth=1.2)
    plt.xlabel("Pixel Intensity", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

def compute_skewness(image):
    """Computes the skewness coefficient manually."""
    pixels = image.ravel()  # Flatten image to 1D array
    N = len(pixels)
    
    mean = np.sum(pixels) / N
    std_dev = np.sqrt(np.sum((pixels - mean) ** 2) / N)
    
    skewness_numerator = np.sum((pixels - mean) ** 3) / N
    skewness_denominator = std_dev ** 3

    skewness = skewness_numerator / skewness_denominator
    return skewness

def compute_hfm(image):
    """Computes the Histogram Flatness Metric (HFM)."""
    histogram, _ = np.histogram(image, bins=2**14, range=(0, 2**14 - 1))
    
    non_zero_bins = histogram[histogram > 0]  # Exclude zero values for geometric mean
    
    if len(non_zero_bins) > 0:
        geometric_mean = np.exp(np.mean(np.log(non_zero_bins)))
    else:
        geometric_mean = 0
    
    arithmetic_mean = np.mean(histogram)
    hfm = geometric_mean / arithmetic_mean if arithmetic_mean != 0 else 0
    return hfm

def compute_kurtosis(image):
    """Computes the histogram peak coefficient (kurtosis) manually."""
    pixels = image.ravel()
    N = len(pixels)
    
    mean = np.sum(pixels) / N
    std_dev = np.sqrt(np.sum((pixels - mean) ** 2) / N)
    
    fourth_moment = np.sum((pixels - mean) ** 4) / N
    kurtosis = fourth_moment / (std_dev ** 4) - 3  # Normalized by variance squared
    return kurtosis

def compute_histogram_spread(image):
    """Computes Histogram Spreadness (HS) of an image."""
    histogram, bin_edges = np.histogram(image, bins=2**14, range=(0, 2**14 - 1))
    cumulative_histogram = np.cumsum(histogram) / np.sum(histogram)
    
    q1_index = np.searchsorted(cumulative_histogram, 0.25)
    q3_index = np.searchsorted(cumulative_histogram, 0.75)
    
    q1 = bin_edges[q1_index]
    q3 = bin_edges[q3_index]
    
    pixel_range = 2**14 - 1  # 16383 for 14-bit images
    hs = (q3 - q1) / pixel_range
    return hs

def compute_covariance(image_x, image_y):
    """Computes the covariance between two bands."""
    mean_x = np.mean(image_x)
    mean_y = np.mean(image_y)
    
    covariance = np.sum((image_x - mean_x) * (image_y - mean_y)) / (image_x.size - 1)
    return covariance

def compute_standard_deviation(band):
    """Calculates the standard deviation of a band."""
    mean = np.mean(band)
    std_dev = np.sqrt(np.sum((band - mean) ** 2) / band.size)
    return std_dev

def compute_covariance_matrix(image_paths):
    """Calculates covariance matrix between multiple image bands."""
    bands = [read_raster_band(path) for path in image_paths]
    num_bands = len(bands)
    
    covariance_matrix = np.zeros((num_bands, num_bands))
    for i in range(num_bands):
        for j in range(num_bands):
            covariance_matrix[i, j] = compute_covariance(bands[i], bands[j])
    return covariance_matrix

def compute_correlation_coefficient(image_x, image_y):
    """Calculates the correlation coefficient between two bands."""
    covariance = compute_covariance(image_x, image_y)
    std_dev_x = compute_standard_deviation(image_x)
    std_dev_y = compute_standard_deviation(image_y)
    return covariance / (std_dev_x * std_dev_y)

def compute_correlation_matrix(image_paths):
    """Calculates the correlation matrix between multiple image bands."""
    bands = [read_raster_band(path) for path in image_paths]
    num_bands = len(bands)
    
    correlation_matrix = np.eye(num_bands)
    for i in range(num_bands):
        for j in range(i + 1, num_bands):
            corr = compute_correlation_coefficient(bands[i], bands[j])
            correlation_matrix[i, j] = corr
            correlation_matrix[j, i] = corr
    return correlation_matrix

def plot_feature_space(image_x, image_y, image_x_label, image_y_label):
    """Plots a two-dimensional feature space scatter plot."""
    x = image_x.ravel()
    y = image_y.ravel()
    valid_mask = (x > 0) & (y > 0)
    x, y = x[valid_mask], y[valid_mask]
    
    plt.figure(figsize=(8, 8))
    plt.scatter(x, y, s=10, c='mediumseagreen', alpha=0.6, edgecolor='k', linewidth=0.5)
    plt.title(f"Feature Space: Band {image_x_label} vs Band {image_y_label}", fontsize=14, fontweight='bold')
    plt.xlabel(f"Band {image_x_label} Intensity", fontsize=12)
    plt.ylabel(f"Band {image_y_label} Intensity", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

def adjust_brightness(img, brightness):
    """
    Adjust the brightness of an image.
    :param img: Numpy array representing the image.
    :param brightness: Brightness adjustment value.
    :return: Adjusted image.
    """
    adjusted_pixels = np.clip(img + brightness, 0, 2**14 - 1).astype(np.uint16)
    return adjusted_pixels

def adjust_contrast(img, contrast):
    """
    Adjust the contrast of an image.
    :param img: Numpy array representing the image.
    :param contrast: Contrast adjustment value.
    :return: Adjusted image.
    """
    F = (259 * (contrast + 255)) / (255 * (259 - contrast))
    adjusted_pixels = F * (img - 8192) + 8192  # 8192 is an approximate DN mean for 14-bit images
    adjusted_pixels = np.clip(adjusted_pixels, 0, 2**14 - 1).astype(np.uint16)
    return adjusted_pixels

def main():
    image_paths = ["V2\Data\Landsat-9\B2.TIF", "V2\Data\Landsat-9\B3.TIF", "V2\Data\Landsat-9\B4.TIF", "V2\Data\Landsat-9\B5.TIF"]
    bands = [read_raster_band(path) for path in image_paths[1:]]
    
    plot_histogram(bands[-1], title="Histogram of Band 5")
    print("=" * 50)
    print("Statistical Metrics for Band 5:")
    print(f"Skewness: {compute_skewness(bands[2]):.4f}")
    print(f"Histogram Flatness Metric (HFM): {compute_hfm(bands[2]):.4f}")
    print(f"Kurtosis: {compute_kurtosis(bands[2]):.4f}")
    print(f"Histogram Spreadness (HS): {compute_histogram_spread(bands[2]):.4f}")
    print(f"Variance of Bands 5: {compute_standard_deviation(bands[-1])**2:.4f}")
    print(f"STD of Bands 5: {compute_standard_deviation(bands[-1]):.4f}")
    print("=" * 50)
    
    print("\nCovariance Matrix:")
    print(np.array2string(compute_covariance_matrix(image_paths[1:]), precision=4, suppress_small=True))
    
    print("\nCorrelation Matrix:")
    print(np.array2string(compute_correlation_matrix(image_paths[1:]), precision=4, suppress_small=True))

    plot_feature_space(bands[0], bands[1], 3, 4)
    plot_feature_space(bands[0], bands[2], 3, 5)
    plot_feature_space(bands[1], bands[2], 4, 5)

    brightness = 100
    contrast = 10

    fig, axes = plt.subplots(len(image_paths[:-1]), 3, figsize=(15, 12))
    fig.suptitle("Image Adjustments: Original, Brightness, Contrast", fontsize=16, fontweight='bold', y=1.02)
    
    for idx, path in enumerate(image_paths[:-1]):
        original_band = read_raster_band(path)
        bright_band = adjust_brightness(original_band, brightness)
        contrast_band = adjust_contrast(original_band, contrast)

        axes[idx, 0].imshow(original_band, cmap='gray')
        axes[idx, 0].set_title(f"Band {idx + 1} - Original", fontsize=12)
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(bright_band, cmap='gray')
        axes[idx, 1].set_title(f"Band {idx + 1} - Brightness Adjusted", fontsize=12)
        axes[idx, 1].axis("off")

        axes[idx, 2].imshow(contrast_band, cmap='gray')
        axes[idx, 2].set_title(f"Band {idx + 1} - Contrast Adjusted", fontsize=12)
        axes[idx, 2].axis("off")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
