"""Item 8: Laplacian of Gaussian (LoG) edge detection, implemented from scratch.

The Laplacian (sum of second spatial derivatives) of a Gaussian-blurred
image is a classic edge operator: edges in the original image become
zero-crossings in the Laplacian response (the response goes from
strongly positive on one side of an edge to strongly negative on the
other, passing through zero at the edge itself), while the Gaussian
blur suppresses spurious zero-crossings from noise that a raw
second-derivative operator would be highly sensitive to. This module
convolves the image with a discrete 5x5 LoG kernel (a difference-based
approximation of the continuous Laplacian-of-Gaussian operator), then
finds edges via zero-crossing detection on the response -- no cv2
edge-detection calls are used at any stage.
"""

import numpy as np
import cv2
from matplotlib import pyplot as plt

from common.paths import data_path

# Discrete 5x5 approximation of the Laplacian-of-Gaussian operator: a
# negative center weight balanced by a ring of positive weights, whose
# net sum is zero (so a uniform/flat region convolves to exactly 0).
LOG_KERNEL = np.array(
    [
        [0, 0, 1, 0, 0],
        [0, 1, 2, 1, 0],
        [1, 2, -16, 2, 1],
        [0, 1, 2, 1, 0],
        [0, 0, 1, 0, 0],
    ],
    dtype=np.float32,
)


def sliding_window(image, kernel, function):
    """Apply an arbitrary per-pixel callback over every position of a sliding kernel window.

    Generalizes convolution and neighborhood-thresholding into one
    primitive: at every pixel, it extracts the (possibly
    border-truncated) image patch under the kernel and the matching
    (possibly border-truncated) portion of the kernel itself, then
    hands both to ``function`` to do whatever it needs with them --
    used below for both the LoG convolution and the zero-crossing scan.

    Args:
        image: 2D array to slide the window across.
        kernel: 2D array defining the window's shape/size (its values
            only matter to the caller's ``function``, not to this
            traversal logic).
        function: Callback invoked as ``function(i, j, region,
            kernel_region)`` at every pixel (i, j), where ``region``
            is the image patch under the window and ``kernel_region``
            is the correspondingly truncated portion of ``kernel``
            (truncated identically at image borders, so the two always
            have matching shapes).
    """
    offset = np.divide(np.subtract(kernel.shape, 1), 2).astype(int)
    for i, j in np.ndindex(image.shape):
        i1, j1 = np.fmax(np.subtract((i, j), offset), (0, 0)).astype(int)
        i2, j2 = np.fmin(np.add((i + 1, j + 1), offset), image.shape).astype(int)
        region = image[i1:i2, j1:j2]

        k1 = np.add(np.subtract((i1, j1), (i, j)), offset)
        k2 = np.add(region.shape, k1)
        kernel_region = kernel[k1[0]:k2[0], k1[1]:k2[1]]

        function(i, j, region, kernel_region)


def apply_zero_cross(image, kernel, threshold):
    """Convolve with `kernel`, then flag zero-crossings around each pixel as edges.

    A pixel is marked as an edge if its own LoG response exceeds
    +/-threshold *and* at least one of its 8 neighbors has the
    opposite-sign response beyond the same threshold -- i.e. the
    response genuinely crosses zero nearby, rather than merely being
    a large-magnitude response of consistent sign (which would just
    indicate a strongly textured but non-edge region).

    Args:
        image: 2D grayscale image to process.
        kernel: Convolution kernel (the 5x5 LoG kernel in practice).
        threshold: Minimum response magnitude on both sides of a
            zero-crossing for it to be reported as an edge; higher
            values suppress weak/noisy edges.

    Returns:
        A 2-tuple ``(log_image, edge_output)``: the raw (pre-threshold)
        LoG convolution response, and the binary (0/255) zero-crossing
        edge map.
    """
    conv_result = np.empty(image.shape, dtype=np.float32)

    def convolution(i, j, region, kern):
        conv_result[i, j] = np.sum(np.multiply(np.asarray(region, dtype=np.float32), kern))

    sliding_window(image, kernel, convolution)
    log_image = conv_result.copy()

    edge_output = np.empty(conv_result.shape, dtype=np.uint8)

    def thresholding(i, j, region, kern):
        center = conv_result[i, j]
        edge_output[i, j] = 255
        if center > threshold:
            if np.count_nonzero(region < -threshold) > 0:
                edge_output[i, j] = 0
        elif center < -threshold:
            if np.count_nonzero(region > threshold) > 0:
                edge_output[i, j] = 0

    sliding_window(conv_result, np.ones((3, 3), dtype=np.uint8), thresholding)

    return log_image, edge_output


def laplacian_of_gaussian(image, threshold=100):
    """Run LoG edge detection end to end: grayscale conversion, convolution, zero-crossing.

    Args:
        image: Input image, grayscale (2D) or BGR (3D, converted internally).
        threshold: Zero-crossing sensitivity; see :func:`apply_zero_cross`.

    Returns:
        The ``(log_image, edge_output)`` pair from :func:`apply_zero_cross`.
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return apply_zero_cross(image, LOG_KERNEL, threshold)


def main():
    """Run LoG edge detection on the sample photo and display the pipeline stages."""
    image = cv2.imread(str(data_path("IMG_5879.JPG")), cv2.IMREAD_GRAYSCALE)
    log_image, log_edges = laplacian_of_gaussian(image)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(image, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(log_image, cmap="gray")
    plt.title("Laplacian of Gaussian Response")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(log_edges, cmap="gray")
    plt.title("Edge Detection Using Zero-Crossing")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()
