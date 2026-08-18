"""Item 11: ISODATA clustering, implemented from scratch.

Iterative Self-Organizing Data Analysis: like K-Means, but clusters
can also split (high internal variance) or merge (centers too close)
between iterations, so the final cluster count is data-driven.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt

from common.paths import data_path

RNG_SEED = 42  # Fixed seed so initial cluster centers are reproducible.


def isodata(data, rng, initial_k=3, max_iter=10, split_threshold=500.0,
            merge_threshold=10.0, min_cluster_size=50):
    indices = rng.choice(len(data), initial_k, replace=False)
    centers = data[indices].astype(np.float32)

    for iteration in range(max_iter):
        # 1. Assignment
        distances = np.linalg.norm(data[:, np.newaxis] - centers, axis=2)
        assignments = np.argmin(distances, axis=1)

        # 2. Update centers + per-cluster variance
        new_centers, cluster_variances = [], []
        for i in range(len(centers)):
            points = data[assignments == i]
            if len(points) == 0:
                continue
            new_center = np.mean(points, axis=0)
            new_centers.append(new_center)
            cluster_variances.append(np.mean(np.sum((points - new_center) ** 2, axis=1)))

        centers = np.array(new_centers)
        print(f"Iteration {iteration + 1}: Number of clusters = {len(centers)}")

        # 3. Split clusters with high internal variance
        centers_after_split = []
        for i, center in enumerate(centers):
            points = data[assignments == i]
            if len(points) < min_cluster_size:
                centers_after_split.append(center)
                continue

            if cluster_variances[i] > split_threshold:
                stds = np.std(points, axis=0)
                max_dim = np.argmax(stds)
                delta = stds[max_dim] / 2.0
                center1, center2 = center.copy(), center.copy()
                center1[max_dim] += delta
                center2[max_dim] -= delta
                centers_after_split.append(center1)
                centers_after_split.append(center2)
            else:
                centers_after_split.append(center)
        centers = np.array(centers_after_split)

        # 4. Merge clusters that are too close to each other
        merged_flag = [False] * len(centers)
        final_centers = []
        for i in range(len(centers)):
            if merged_flag[i]:
                continue
            for j in range(i + 1, len(centers)):
                if merged_flag[j]:
                    continue
                if np.linalg.norm(centers[i] - centers[j]) < merge_threshold:
                    centers[i] = (centers[i] + centers[j]) / 2.0
                    merged_flag[j] = True
            final_centers.append(centers[i])
        centers = np.array(final_centers)

    distances = np.linalg.norm(data[:, np.newaxis] - centers, axis=2)
    final_assignments = np.argmin(distances, axis=1)
    return final_assignments, centers


def main():
    image = cv2.imread(str(data_path("Butterfly.png")))
    if image is None:
        print("Image not found.")
        return

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixel_data = np.float32(image_rgb.reshape((-1, 3)))

    rng = np.random.default_rng(RNG_SEED)
    assignments, centers = isodata(
        pixel_data, rng,
        initial_k=3,
        max_iter=5,
        split_threshold=2000.0,
        merge_threshold=20.0,
        min_cluster_size=2000,
    )

    segmented_data = centers[assignments]
    segmented_image = segmented_data.reshape(image_rgb.shape).astype(np.uint8)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(image_rgb)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("ISODATA Segmented Image")
    plt.imshow(segmented_image)
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()
