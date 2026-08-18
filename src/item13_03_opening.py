"""Item 13: Binary opening (erosion followed by dilation), from scratch.

Opening = dilate(erode(image)). The initial erosion strips anything
too small or too thin for the structuring element to fit inside (thin
protrusions, isolated speckle noise), and the following dilation
restores the surviving regions to approximately their original size --
so the net effect is noise/small-object removal while leaving larger
structures' overall size roughly unchanged (unlike using erosion
alone, which would shrink everything).
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt

from common.paths import data_path
from item13_01_dilation import binary_dilation
from item13_02_erosion import binary_erosion


def opening(image, kernel):
    """Apply morphological opening: erosion, then dilation, with the same structuring element.

    Args:
        image: 2D binary (0/255) image.
        kernel: Binary structuring element.

    Returns:
        The opened binary image.
    """
    return binary_dilation(binary_erosion(image, kernel), kernel)


def main():
    """Open the sample binary image with a 3x3 square structuring element and display it."""
    image = cv2.imread(str(data_path("Opening.png")), 0)
    image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)[1]

    kernel = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=np.uint8)
    opened_image = opening(image, kernel)

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.title("Original Binary Image")
    plt.imshow(image, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("After Opening (Erosion + Dilation)")
    plt.imshow(opened_image, cmap="gray")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()
