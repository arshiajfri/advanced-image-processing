"""Item 13: Hit-or-Miss transform, from scratch, used here for corner detection.

Uses ternary structuring elements (1 = must be foreground, 0 = must be
background, -1 = don't care) for each of the four corner orientations,
then combines the four hits with a logical OR.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt

from common.paths import data_path

# ---- Corner-detecting ternary kernels (top-left, top-right, bottom-left, bottom-right) ----
KERNEL_TL = np.array([
    [-1, 1, -1],
    [1, 1, 0],
    [-1, 0, 0],
], dtype=np.int8)

KERNEL_TR = np.array([
    [-1, 1, -1],
    [0, 1, 1],
    [0, 0, -1],
], dtype=np.int8)

KERNEL_BL = np.array([
    [-1, 0, 0],
    [1, 1, 0],
    [-1, 1, -1],
], dtype=np.int8)

KERNEL_BR = np.array([
    [0, 0, -1],
    [0, 1, 1],
    [-1, 1, -1],
], dtype=np.int8)


def parse_ternary_kernel(kernel):
    """Split a ternary kernel into foreground-required (S1) and
    background-required (S2) offset lists relative to the kernel center."""
    s1, s2 = [], []
    rows, cols = kernel.shape
    center_r, center_c = rows // 2, cols // 2

    for r in range(rows):
        for c in range(cols):
            val = kernel[r, c]
            dr, dc = r - center_r, c - center_c
            if val == 1:
                s1.append((dr, dc))
            elif val == 0:
                s2.append((dr, dc))
    return s1, s2


def erosion_with_coords(image, coords):
    """Erosion restricted to an arbitrary offset list rather than a full window."""
    h, w = image.shape
    output = np.zeros_like(image)
    bin_image = (image // 255).astype(np.uint8)

    for r in range(h):
        for c in range(w):
            match = True
            for dr, dc in coords:
                rr, cc = r + dr, c + dc
                if rr < 0 or rr >= h or cc < 0 or cc >= w or bin_image[rr, cc] == 0:
                    match = False
                    break
            if match:
                output[r, c] = 255

    return output


def hit_or_miss_ternary(image, kernel):
    s1, s2 = parse_ternary_kernel(kernel)
    complement = 255 - image
    erosion1 = erosion_with_coords(image, s1)
    erosion2 = erosion_with_coords(complement, s2)
    return np.logical_and(erosion1 > 0, erosion2 > 0).astype(np.uint8) * 255


def main():
    image = cv2.imread(str(data_path("rect.png")), 0)
    _, image_bin = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

    corners_tl = hit_or_miss_ternary(image_bin, KERNEL_TL)
    corners_tr = hit_or_miss_ternary(image_bin, KERNEL_TR)
    corners_bl = hit_or_miss_ternary(image_bin, KERNEL_BL)
    corners_br = hit_or_miss_ternary(image_bin, KERNEL_BR)

    corners_all = np.logical_or.reduce([
        corners_tl > 0, corners_tr > 0, corners_bl > 0, corners_br > 0,
    ]).astype(np.uint8) * 255

    plt.figure(figsize=(12, 6))

    plt.subplot(2, 3, 1)
    plt.title("Original Binary Image")
    plt.imshow(image_bin, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.title("Top-Left Corners")
    plt.imshow(corners_tl, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.title("Top-Right Corners")
    plt.imshow(corners_tr, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.title("Bottom-Left Corners")
    plt.imshow(corners_bl, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.title("Bottom-Right Corners")
    plt.imshow(corners_br, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.title("All Corners Combined (OR)")
    plt.imshow(corners_all, cmap="gray")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
