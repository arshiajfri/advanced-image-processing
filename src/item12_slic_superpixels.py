"""Item 12: SLIC superpixels, implemented from scratch
(no cv2.ximgproc.createSuperpixelSLIC).

Cluster centers are seeded on a regular grid (nudged to the local
minimum-gradient position in LAB space), then iteratively refined by
assigning each pixel to the nearest center in combined color+spatial
distance and recomputing centers, following Achanta et al.'s SLIC.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt

from common.paths import data_path


def compute_gradient(img_lab):
    L = img_lab[:, :, 0]
    grad = np.zeros(L.shape)
    grad[1:-1, 1:-1] = np.sqrt((L[1:-1, 2:] - L[1:-1, :-2]) ** 2 +
                               (L[2:, 1:-1] - L[:-2, 1:-1]) ** 2)
    return grad


def initialize_cluster_centers(img_lab, k):
    h, w, _ = img_lab.shape
    n = h * w
    s = int(np.sqrt(n / k))  # Grid step size
    centers = []

    gradient = compute_gradient(img_lab)

    for y in range(s // 2, h, s):
        for x in range(s // 2, w, s):
            y_min, y_max = max(y - 1, 0), min(y + 1, h - 1)
            x_min, x_max = max(x - 1, 0), min(x + 1, w - 1)
            local_grad = gradient[y_min:y_max + 1, x_min:x_max + 1]
            min_index = np.unravel_index(np.argmin(local_grad), local_grad.shape)
            new_y, new_x = y_min + min_index[0], x_min + min_index[1]
            l_val, a_val, b_val = img_lab[new_y, new_x]
            centers.append([new_y, new_x, l_val, a_val, b_val])

    return np.array(centers, dtype=np.float64), s


def slic_segmentation(img, k=200, m=20, max_iter=10):
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float64)
    h, w, _ = img_lab.shape
    centers, s = initialize_cluster_centers(img_lab, k)
    n_centers = centers.shape[0]

    labels = -1 * np.ones((h, w), dtype=np.int32)
    distances = np.full((h, w), np.inf)

    for _ in range(max_iter):
        for i, center in enumerate(centers):
            cy, cx, cL, ca, cb = center
            y_start, y_end = int(max(cy - s, 0)), int(min(cy + s, h))
            x_start, x_end = int(max(cx - s, 0)), int(min(cx + s, w))

            for y in range(y_start, y_end):
                for x in range(x_start, x_end):
                    L, a, b = img_lab[y, x]
                    d_lab = np.sqrt((L - cL) ** 2 + (a - ca) ** 2 + (b - cb) ** 2)
                    d_xy = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
                    d = np.sqrt(d_lab ** 2 + (d_xy / s * m) ** 2)
                    if d < distances[y, x]:
                        distances[y, x] = d
                        labels[y, x] = i

        new_centers = np.zeros_like(centers)
        count = np.zeros((n_centers, 1))
        for y in range(h):
            for x in range(w):
                label = labels[y, x]
                if label >= 0:
                    new_centers[label, 0] += y
                    new_centers[label, 1] += x
                    new_centers[label, 2] += img_lab[y, x, 0]
                    new_centers[label, 3] += img_lab[y, x, 1]
                    new_centers[label, 4] += img_lab[y, x, 2]
                    count[label] += 1

        for i in range(n_centers):
            new_centers[i] = new_centers[i] / count[i] if count[i] > 0 else centers[i]

        shift = np.sum(np.sqrt(np.sum((centers - new_centers) ** 2, axis=1)))
        if shift < 1:
            break
        centers = new_centers.copy()
        distances.fill(np.inf)

    return labels


def get_clustered_image(img, labels):
    clustered_img = np.zeros_like(img, dtype=np.uint8)
    for label in np.unique(labels):
        mask = labels == label
        if np.sum(mask) > 0:
            clustered_img[mask] = np.mean(img[mask], axis=0).astype(np.uint8)
    return clustered_img


def get_contour_image(img, labels):
    contours = np.zeros(labels.shape, dtype=np.uint8)
    h, w = labels.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if (labels[y, x] != labels[y, x - 1] or labels[y, x] != labels[y, x + 1] or
                    labels[y, x] != labels[y - 1, x] or labels[y, x] != labels[y + 1, x]):
                contours[y, x] = 255

    img_contour = img.copy()
    img_contour[contours == 255] = [255, 255, 255]  # White contour lines
    return img_contour


def main():
    img_path = data_path("Parrot.png")
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"Error: Image not found at {img_path}")
        return

    k = 200
    labels = slic_segmentation(img, k=k, m=20, max_iter=10)

    clusters_img = get_clustered_image(img, labels)
    contour_img = get_contour_image(img, labels)

    fig, axs = plt.subplots(1, 3, figsize=(15, 7))

    axs[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axs[0].set_title("Original Image")
    axs[0].axis("off")

    axs[1].imshow(cv2.cvtColor(clusters_img, cv2.COLOR_BGR2RGB))
    axs[1].set_title("Clustered Image without Contours")
    axs[1].axis("off")

    axs[2].imshow(cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB))
    axs[2].set_title("Clustered Image with Contours")
    axs[2].axis("off")

    plt.show()


if __name__ == "__main__":
    main()
