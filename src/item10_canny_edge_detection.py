"""Item 10: Canny edge detection, implemented from scratch.

Reproduces the canonical Canny (1986) pipeline stage by stage:

    1. Gaussian smoothing, to suppress noise before differentiation.
    2. Sobel gradients, giving per-pixel edge strength and direction.
    3. Non-maximum suppression, thinning wide gradient ridges down to
       single-pixel-wide edges by keeping only local maxima along the
       gradient direction.
    4. Double thresholding + hysteresis edge-linking, which is what
       distinguishes Canny from a simple thresholded-gradient
       detector: pixels are classified as strong/weak/background by
       two thresholds, and weak pixels are only kept if they connect
       (via a chain of other weak pixels) back to a strong one --
       recovering broken edges from strong-response segments without
       letting isolated noise-driven weak responses through.

No cv2.Canny or other cv2 edge-detection call is used at any stage.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt

from common.paths import data_path


def gaussian_kernel(size, sigma):
    """Build a size x size Gaussian smoothing kernel.

    Args:
        size: Kernel side length (should be odd).
        sigma: Gaussian standard deviation, in pixels.

    Returns:
        A normalized (sums to 1) 2D array.
    """
    ax = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / np.sum(kernel)


def apply_kernel(img, kernel):
    """Manual 2D convolution with edge-replicated padding.

    Args:
        img: 2D input array.
        kernel: 2D convolution kernel.

    Returns:
        A float array the same shape as ``img``.
    """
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

    Each pixel's gradient direction is snapped to one of 4 discrete
    orientations (0, 45, 90, 135 degrees), selecting the pair of
    neighbors that lie along that direction; a pixel survives only if
    its gradient magnitude is >= both neighbors' (otherwise it's part
    of a wider ridge and gets suppressed to 0, leaving only the
    ridge's true peak).

    Mutates and reads `mag` in place (rather than comparing against a
    frozen copy) to match the original script's behavior exactly: a
    pixel's neighbor may itself have already been zeroed earlier in
    this same scan, which affects later comparisons.

    Args:
        mag: Gradient magnitude array (mutated and returned).
        ang: Gradient direction array, in degrees, same shape as ``mag``.

    Returns:
        ``mag``, thinned in place.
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
    """Classify each (already non-max-suppressed) pixel as background (0), weak (1), or strong (2).

    Args:
        mag: Suppressed gradient magnitude array.
        weak_th: Minimum magnitude to be considered an edge at all.
        strong_th: Minimum magnitude to be considered an edge on its
            own merits, without needing hysteresis support.

    Returns:
        A same-shape uint8 array of {0, 1, 2} classifications.
    """
    edge_class = np.zeros(mag.shape, dtype=np.uint8)
    edge_class[mag >= strong_th] = 2
    edge_class[(mag >= weak_th) & (mag < strong_th)] = 1
    return edge_class


def hysteresis(edge_class):
    """Keep strong edges, plus weak edges 8-connected to a strong edge.

    This is the edge-linking step that double-thresholding alone
    doesn't provide, and its absence was a real bug in an earlier
    version of this script (the classification was computed but never
    actually applied to the returned edge map -- see the project
    README's Engineering Notes). Implemented as an iterative
    flood-fill (explicit stack, not recursion, to avoid Python's
    recursion-depth limit on large images): start from every strong
    pixel, then repeatedly pull neighbors that are at least weak and
    haven't been visited yet, marking each one as a kept edge.

    Args:
        edge_class: {0, 1, 2} classification array from
            :func:`double_threshold`.

    Returns:
        A binary (0/255) edge map: strong pixels plus every weak pixel
        reachable from a strong pixel through a chain of weak/strong
        neighbors.
    """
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
    """Run the full Canny pipeline: grayscale -> smooth -> gradients -> NMS -> hysteresis.

    Args:
        img: Input BGR image.
        weak_th: Lower hysteresis threshold; defaults to 10% of the
            image's peak gradient magnitude if not given.
        strong_th: Upper hysteresis threshold; defaults to 50% of the
            image's peak gradient magnitude if not given.

    Returns:
        A binary (0/255) edge map, the same size as the grayscale
        input.
    """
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
    """Run Canny edge detection on the sample photo and display before/after."""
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
