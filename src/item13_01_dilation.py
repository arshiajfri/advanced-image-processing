"""Item 13: Binary dilation, implemented from scratch (no cv2.dilate).

Dilation is one of the two foundational operators of mathematical
morphology (the other being erosion, item 13.2). It grows foreground
regions: a pixel becomes foreground in the output if the structuring
element, centered there, overlaps *any* foreground pixel in the input
-- the set-theoretic union of the input shifted by every "on" offset
in the structuring element. Used on its own it fills small holes and
gaps and thickens thin structures; combined with erosion it underlies
opening (item 13.3) and closing (item 13.4).
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt

from common.paths import data_path


def binary_dilation(image, kernel):
    """Dilate a binary image with a given structuring element.

    Args:
        image: 2D binary (0/255) image.
        kernel: Binary structuring element (1 = included offset); its
            shape defines the neighborhood examined at each pixel.

    Returns:
        The dilated binary image, same shape as ``image``. Border
        pixels within half the kernel size of the edge are left as
        background (0), since a full-size neighborhood can't be
        extracted there.
    """
    img_height, img_width = image.shape
    kernel_height, kernel_width = kernel.shape
    pad_h, pad_w = kernel_height // 2, kernel_width // 2

    dilated_image = np.zeros_like(image)

    for i in range(pad_h, img_height - pad_h):
        for j in range(pad_w, img_width - pad_w):
            region = image[i - pad_h:i + pad_h + 1, j - pad_w:j + pad_w + 1]
            if np.any(region[kernel == 1]):
                dilated_image[i, j] = 255

    return dilated_image


def main():
    """Dilate the sample binary image with a 3x3 square structuring element and display it."""
    image = cv2.imread(str(data_path("circles.png")), 0)
    image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)[1]

    kernel = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=np.uint8)
    dilated_result = binary_dilation(image, kernel)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title("Original Binary Image")
    plt.imshow(image, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Dilated Binary Image")
    plt.imshow(dilated_result, cmap="gray")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()
