"""Item 9: Difference of Gaussians (DoG) edge detection, implemented from scratch.

DoG is a cheap, close approximation to the Laplacian of Gaussian used
in item 8: subtracting a heavily-blurred copy of an image from a
lightly-blurred copy approximates the second-derivative response the
LoG kernel computes directly, without needing a Laplacian kernel at
all -- this is the same approximation that underlies SIFT's
scale-space pyramid in item 7. Blurs the image with two Gaussian
kernels of different sigma, takes their difference, and detects edges
via zero-crossing (no cv2 filter or edge-detection calls beyond
cv2.normalize for display scaling).
"""

import numpy as np
import cv2
from matplotlib import pyplot as plt

from common.paths import data_path


def gaussian_kernel(sigma):
    """Build an NxN Gaussian smoothing kernel (N = 6*sigma + 1, rounded up to odd).

    Args:
        sigma: Gaussian standard deviation, in pixels.

    Returns:
        A normalized (sums to 1) 2D array.
    """
    size = int(6 * sigma) + 1
    if size % 2 == 0:
        size += 1

    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    for i in range(size):
        for j in range(size):
            x, y = i - center, j - center
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return kernel / np.sum(kernel)


def convolve(image, kernel):
    """Manual (nested-loop) 2D convolution with zero padding.

    Args:
        image: 2D input array.
        kernel: 2D convolution kernel, applied with its center aligned
            to each output pixel.

    Returns:
        A float32 array the same shape as ``image``.
    """
    img_h, img_w = image.shape
    k_h, k_w = kernel.shape
    pad_h, pad_w = k_h // 2, k_w // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant", constant_values=0)
    output = np.zeros_like(image, dtype=np.float32)

    for i in range(img_h):
        for j in range(img_w):
            region = padded[i:i + k_h, j:j + k_w]
            output[i, j] = np.sum(region * kernel)
    return output


def dog_operator(image, sigma1, sigma2):
    """Compute the Difference of Gaussians: two blurs at different scales, subtracted.

    Args:
        image: 2D grayscale input.
        sigma1: Standard deviation of the "fine" (less-blurred) Gaussian.
        sigma2: Standard deviation of the "coarse" (more-blurred)
            Gaussian; sigma2 > sigma1 is expected so the difference
            approximates a band-pass filter centered between the two scales.

    Returns:
        The signed float32 difference image (positive where the finer
        blur exceeds the coarser one, negative where the reverse holds).
    """
    blurred1 = convolve(image, gaussian_kernel(sigma1))
    blurred2 = convolve(image, gaussian_kernel(sigma2))
    return blurred1 - blurred2


def zero_cross(image, threshold):
    """Flag a pixel as an edge if it and a 4-neighbor straddle +/-threshold.

    Args:
        image: Signed response image (the DoG output).
        threshold: Minimum magnitude on both sides of the crossing.

    Returns:
        A binary (0/255) edge map.
    """
    edge_output = np.zeros_like(image, dtype=np.uint8)

    for i in range(1, image.shape[0] - 1):
        for j in range(1, image.shape[1] - 1):
            if (image[i, j] > threshold and
                    (image[i - 1, j] < -threshold or image[i + 1, j] < -threshold or
                     image[i, j - 1] < -threshold or image[i, j + 1] < -threshold)):
                edge_output[i, j] = 255
            elif (image[i, j] < -threshold and
                    (image[i - 1, j] > threshold or image[i + 1, j] > threshold or
                     image[i, j - 1] > threshold or image[i, j + 1] > threshold)):
                edge_output[i, j] = 255

    return edge_output


def main():
    """Run DoG edge detection on the sample photo and display the pipeline stages."""
    img = cv2.imread(str(data_path("IMG_5879.JPG")), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error loading image!")
        return

    sigma1, sigma2 = 1, 40
    dog_img = dog_operator(img, sigma1, sigma2)

    dog_img_norm = cv2.normalize(dog_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    zero_crossed_edges = zero_cross(dog_img, threshold=10)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(dog_img_norm, cmap="gray")
    plt.title("Difference of Gaussian (DoG)")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(zero_crossed_edges, cmap="gray")
    plt.title("Zero-Crossing Edges")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()
