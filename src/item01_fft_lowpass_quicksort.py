"""Item 1: 2D FFT, Gaussian low-pass filtering, inverse FFT, and Quicksort.

1.1 Direct 2D FFT of Landsat-9 band 5.
2.1 Removes high frequencies from the FFT result with a Gaussian
    low-pass mask.
3.1 Inverse FFT of the filtered result.
4.1 A recursive Quicksort run over a group of data (the flattened
    original spectrum), to satisfy the assignment's separate sorting
    requirement.
"""

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from common.paths import data_path


def read_raster_band(image_path):
    """Read the first band of a raster image as a 2D array."""
    with rasterio.open(image_path) as dataset:
        return dataset.read(1)


def compute_fft2(image):
    return np.fft.fft2(image)


def create_gaussian_lowpass_mask(shape, sigma=30):
    rows, cols = shape
    cr, cc = rows // 2, cols // 2
    x = np.linspace(-cc, cc, cols)
    y = np.linspace(-cr, cr, rows)
    X, Y = np.meshgrid(x, y)
    return np.exp(-(X**2 + Y**2) / (2 * sigma**2))


def apply_gaussian_lowpass(fft_result, sigma=30):
    fft_shifted = np.fft.fftshift(fft_result)
    filter_mask = create_gaussian_lowpass_mask(fft_result.shape, sigma)
    filtered_fft = fft_shifted * filter_mask
    return np.fft.ifftshift(filtered_fft)


def compute_ifft2(filtered_fft):
    return np.abs(np.fft.ifft2(filtered_fft))


def quicksort(arr):
    """Textbook recursive Quicksort (item 4.1)."""
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)


def process_image(image_path, sigma=60):
    image = read_raster_band(image_path)

    fft_result = compute_fft2(image)
    original_spectrum = np.log1p(np.abs(np.fft.fftshift(fft_result)))

    filtered_fft = apply_gaussian_lowpass(fft_result, sigma=sigma)
    filtered_spectrum = np.log1p(np.abs(np.fft.fftshift(filtered_fft)))

    sorted_spectrum = quicksort(list(original_spectrum.flatten()))
    print("Quick Sort (first 10 values):", sorted_spectrum[:10])

    filtered_image = compute_ifft2(filtered_fft)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    axes[0, 0].imshow(image, cmap="gray")
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(original_spectrum, cmap="gray")
    axes[0, 1].set_title("Original Frequency Spectrum")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(filtered_spectrum, cmap="gray")
    axes[1, 0].set_title("Filtered Frequency Spectrum")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(filtered_image, cmap="gray", vmin=np.min(image), vmax=np.max(image))
    axes[1, 1].set_title("Filtered Image (Gaussian Low-Pass)")
    axes[1, 1].axis("off")

    plt.tight_layout()
    plt.show()


def main():
    process_image(data_path("Landsat-9", "B5.TIF"))


if __name__ == "__main__":
    main()
