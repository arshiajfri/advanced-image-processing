"""Item 8: Laplacian of Gaussian (LoG) edge detection, implemented from scratch.

Convolves the image with a 5x5 LoG kernel, then finds edges via
zero-crossing detection on the response (no cv2 edge-detection calls).
"""

import numpy as np
import cv2
from matplotlib import pyplot as plt

from common.paths import data_path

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
    """Apply `function(i, j, image_region, kernel_region)` at every pixel,
    handling border truncation of the kernel."""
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
    """Convolve with `kernel`, then flag zero-crossings around each pixel as edges."""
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
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return apply_zero_cross(image, LOG_KERNEL, threshold)


def main():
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
