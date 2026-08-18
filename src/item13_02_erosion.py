"""Item 13: Binary erosion, implemented from scratch (no cv2.erode).

Erosion is dilation's structural dual: it shrinks foreground regions.
A pixel remains foreground in the output only if the structuring
element, centered there, fits *entirely* within the foreground -- the
set-theoretic complement of dilating the background. Used on its own
it strips thin protrusions and small isolated foreground specks;
combined with dilation it underlies opening (item 13.3) and closing
(item 13.4).
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt

from common.paths import data_path


def binary_erosion(image, kernel):
    """Erode a binary image with a given structuring element.

    Args:
        image: 2D binary (0/255) image.
        kernel: Binary structuring element (1 = included offset);
            every "on" position must be foreground for the center
            pixel to survive.

    Returns:
        The eroded binary image, same shape as ``image``. Border
        pixels within half the kernel size of the edge are left as
        background (0), since a full-size neighborhood can't be
        extracted there.
    """
    img_height, img_width = image.shape
    kernel_height, kernel_width = kernel.shape
    pad_h, pad_w = kernel_height // 2, kernel_width // 2

    eroded_image = np.zeros_like(image)

    for i in range(pad_h, img_height - pad_h):
        for j in range(pad_w, img_width - pad_w):
            region = image[i - pad_h:i + pad_h + 1, j - pad_w:j + pad_w + 1]
            if np.all(region[kernel == 1]):
                eroded_image[i, j] = 255

    return eroded_image


def main():
    """Erode the sample binary image with a 3x3 square structuring element and display it."""
    image = cv2.imread(str(data_path("circles.png")), 0)
    image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)[1]

    kernel = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=np.uint8)
    eroded_result = binary_erosion(image, kernel)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title("Original Binary Image")
    plt.imshow(image, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Eroded Binary Image")
    plt.imshow(eroded_result, cmap="gray")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()
