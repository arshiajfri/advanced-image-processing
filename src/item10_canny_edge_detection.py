"""Item 10: Canny edge detection, implemented from scratch.

Gaussian smoothing, Sobel gradients, non-maximum suppression, and
double-thresholding with hysteresis edge-linking are all done manually
(no cv2.Canny or other cv2 edge-detection call).
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt

from common.paths import data_path


def gaussian_kernel(size, sigma):
    ax = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / np.sum(kernel)


def apply_kernel(img, kernel):
    """Manual convolution with edge-replicated padding."""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded_img = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
    output = np.zeros_like(img, dtype=float)

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded_img[i:i + kh, j:j + kw]
            output[i, j] = np.sum(region * kernel)
    return output


def non_maximum_suppression(mag, ang):
    """Thin edges to 1px along the gradient direction.

    Mutates and reads `mag` in place (rather than comparing against a
    frozen copy) to match the original script's behavior exactly: a
    pixel's neighbor may itself have already been zeroed earlier in
    this same scan, which affects later comparisons.
    """
    height, width = mag.shape

    for i_x in range(width):
        for i_y in range(height):
            grad_ang = ang[i_y, i_x]
            grad_ang = abs(grad_ang - 180) if abs(grad_ang) > 180 else abs(grad_ang)

            if grad_ang <= 22.5:
                n1, n2 = (i_x - 1, i_y), (i_x + 1, i_y)
            elif grad_ang <= 67.5:
                n1, n2 = (i_x - 1, i_y - 1), (i_x + 1, i_y + 1)
            elif grad_ang <= 112.5:
                n1, n2 = (i_x, i_y - 1), (i_x, i_y + 1)
            elif grad_ang <= 157.5:
                n1, n2 = (i_x - 1, i_y + 1), (i_x + 1, i_y - 1)
            else:
                n1, n2 = (i_x - 1, i_y), (i_x + 1, i_y)

            n1_x, n1_y = n1
            if 0 <= n1_x < width and 0 <= n1_y < height:
                if mag[i_y, i_x] < mag[n1_y, n1_x]:
                    mag[i_y, i_x] = 0
                    continue

            n2_x, n2_y = n2
            if 0 <= n2_x < width and 0 <= n2_y < height:
                if mag[i_y, i_x] < mag[n2_y, n2_x]:
                    mag[i_y, i_x] = 0

    return mag


def double_threshold(mag, weak_th, strong_th):
    """Classify each pixel as background (0), weak (1), or strong (2)."""
    edge_class = np.zeros(mag.shape, dtype=np.uint8)
    edge_class[mag >= strong_th] = 2
    edge_class[(mag >= weak_th) & (mag < strong_th)] = 1
    return edge_class


def hysteresis(edge_class):
    """Keep strong edges, plus weak edges 8-connected to a strong edge
    (the edge-linking step double-thresholding alone doesn't provide)."""
    height, width = edge_class.shape
    result = np.zeros((height, width), dtype=np.uint8)
    visited = np.zeros((height, width), dtype=bool)

    stack = list(zip(*np.nonzero(edge_class == 2)))
    for y, x in stack:
        result[y, x] = 255
        visited[y, x] = True

    while stack:
        y, x = stack.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and not visited[ny, nx] and edge_class[ny, nx] >= 1:
                    visited[ny, nx] = True
                    result[ny, nx] = 255
                    stack.append((ny, nx))

    return result


def canny_edge_detector(img, weak_th=None, strong_th=None):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    g_kernel = gaussian_kernel(5, 1.4)
    img = apply_kernel(img, g_kernel)

    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])

    img_float = img.astype(np.float32)
    gx = apply_kernel(img_float, sobel_x)
    gy = apply_kernel(img_float, sobel_y)

    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx) * (180 / np.pi)

    mag_max = np.max(mag)
    weak_th = weak_th if weak_th else mag_max * 0.1
    strong_th = strong_th if strong_th else mag_max * 0.5

    mag = non_maximum_suppression(mag, ang)
    edge_class = double_threshold(mag, weak_th, strong_th)
    return hysteresis(edge_class)


def main():
    img = cv2.imread(str(data_path("IMG_5879.JPG")))
    canny_edges = canny_edge_detector(img)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(canny_edges, cmap="gray")
    plt.title("Canny Edge Detection")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()
