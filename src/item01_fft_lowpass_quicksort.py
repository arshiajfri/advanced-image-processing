"""Item 1: 2D FFT, Gaussian low-pass filtering, inverse FFT, and Quicksort.

Demonstrates the standard frequency-domain filtering pipeline applied
to a single Landsat-9 band:

    1.1 Direct 2D FFT of the band, producing a complex spectrum.
    2.1 Suppression of high spatial frequencies via a Gaussian
        low-pass mask multiplied elementwise onto the (shifted)
        spectrum -- this is a smoothing/denoising filter, since high
        spatial frequencies correspond to fine detail and noise.
    3.1 Inverse FFT of the filtered spectrum, reconstructing a
        smoothed spatial-domain image.
    4.1 A textbook recursive Quicksort, run separately over the
        flattened spectrum data, to satisfy the assignment's
        independent sorting-algorithm requirement.

The Gaussian mask is applied in the *shifted* frequency domain (zero
frequency centered) so that "low frequency" corresponds directly to
"near the center of the image" -- a simple 2D Gaussian bump centered
on the DC component therefore acts as a low-pass filter.
"""

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from common.paths import data_path


def read_raster_band(image_path):
    """Read the first band of a raster image as a 2D NumPy array.

    Args:
        image_path: Path to a GDAL-readable raster (e.g. a GeoTIFF).

    Returns:
        A 2D array of raw digital-number (DN) pixel values.
    """
    with rasterio.open(image_path) as dataset:
        return dataset.read(1)


def compute_fft2(image):
    """Compute the 2D Discrete Fourier Transform of a spatial-domain image.

    Args:
        image: 2D real-valued array.

    Returns:
        The complex-valued 2D spectrum (unshifted -- DC in the corner).
    """
    return np.fft.fft2(image)


def create_gaussian_lowpass_mask(shape, sigma=30):
    """Build a centered 2D Gaussian attenuation mask for the frequency domain.

    Args:
        shape: (rows, cols) of the spectrum the mask will multiply.
        sigma: Standard deviation of the Gaussian, in frequency-domain
            pixels. Smaller sigma -> more aggressive smoothing (a
            narrower passband around the DC component).

    Returns:
        A 2D array of the same shape, valued in (0, 1], centered at
        the spectrum's midpoint (i.e. matching an fftshift-ed spectrum).
    """
    rows, cols = shape
    cr, cc = rows // 2, cols // 2
    x = np.linspace(-cc, cc, cols)
    y = np.linspace(-cr, cr, rows)
    X, Y = np.meshgrid(x, y)
    return np.exp(-(X**2 + Y**2) / (2 * sigma**2))


def apply_gaussian_lowpass(fft_result, sigma=30):
    """Apply a centered Gaussian low-pass filter to an unshifted FFT result.

    Args:
        fft_result: Complex spectrum as returned by :func:`compute_fft2`
            (DC component in the corner, not yet shifted).
        sigma: Gaussian mask standard deviation; see
            :func:`create_gaussian_lowpass_mask`.

    Returns:
        The filtered spectrum, shifted back to the original
        (unshifted, corner-DC) layout expected by :func:`compute_ifft2`.
    """
    fft_shifted = np.fft.fftshift(fft_result)
    filter_mask = create_gaussian_lowpass_mask(fft_result.shape, sigma)
    filtered_fft = fft_shifted * filter_mask
    return np.fft.ifftshift(filtered_fft)


def compute_ifft2(filtered_fft):
    """Invert a 2D FFT back to the spatial domain.

    Args:
        filtered_fft: Complex spectrum, unshifted layout.

    Returns:
        The reconstructed real-valued spatial-domain image (magnitude
        of the generally-complex inverse transform, since numerical
        round-trip error leaves a negligible imaginary component).
    """
    return np.abs(np.fft.ifft2(filtered_fft))


def quicksort(arr):
    """Sort a list via the classic recursive Quicksort algorithm (item 4.1).

    Partitions around a middle-element pivot into elements strictly
    less than, equal to, and strictly greater than the pivot, then
    recursively sorts the two unequal partitions and concatenates the
    three. Average-case time complexity O(n log n); worst case O(n^2)
    on adversarial (already-sorted) input, which the middle-pivot
    choice makes unlikely for typical data.

    Args:
        arr: A list of comparable (orderable) values.

    Returns:
        A new list containing the same elements in ascending order.
    """
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)


def process_image(image_path, sigma=60):
    """Run the full FFT -> low-pass -> inverse-FFT -> sort pipeline and display it.

    Args:
        image_path: Path to the single-band raster to process.
        sigma: Gaussian low-pass filter standard deviation, in
            frequency-domain pixels (larger sigma -> gentler filtering,
            closer to the unfiltered original).
    """
    image = read_raster_band(image_path)

    fft_result = compute_fft2(image)
    # log1p compresses the spectrum's huge dynamic range (the DC term
    # dominates by orders of magnitude) so the visualization isn't
    # just a single bright dot.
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
