"""Item 13: Binary closing (dilation followed by erosion), from scratch.

Closing = erode(dilate(image)) -- opening's dual. The initial dilation
fills small holes and bridges narrow gaps between nearby foreground
regions, and the following erosion restores the surviving regions to
approximately their original size -- so the net effect is hole-filling
and small-gap-bridging while leaving overall object size roughly
unchanged.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt

from common.paths import data_path
from item13_01_dilation import binary_dilation
from item13_02_erosion import binary_erosion


def binary_closing(image, kernel):
    """Apply morphological closing: dilation, then erosion, with the same structuring element.

    Args:
        image: 2D binary (0/255) image.
        kernel: Binary structuring element.

    Returns:
        The closed binary image.
    """
    return binary_erosion(binary_dilation(image, kernel), kernel)


def main():
    """Close the sample binary image with a 3x3 square structuring element and display it."""
    image = cv2.imread(str(data_path("circles.png")), 0)
    image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)[1]

    kernel = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=np.uint8)
    closed_image = binary_closing(image, kernel)

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 2, 1)
    plt.title("Original Binary Image")
    plt.imshow(image, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Image After Closing (Dilation + Erosion)")
    plt.imshow(closed_image, cmap="gray")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()
