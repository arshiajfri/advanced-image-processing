"""Item 11: K-Means color clustering / quantization, implemented from scratch
(no sklearn.cluster.KMeans or cv2.kmeans).
"""

import numpy as np
import matplotlib.pyplot as plt
import cv2

from common.paths import data_path

RNG_SEED = 42  # Fixed seed so centroid initialization is reproducible.


def read_image(path):
    img = cv2.imread(str(path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img / 255.0


def initialize_centroids(img, num_clusters, rng):
    points = img.reshape((-1, img.shape[2]))
    num_points, num_features = points.shape

    centroids = np.zeros((num_clusters, num_features))
    for i in range(num_clusters):
        random_indices = rng.choice(num_points, size=10, replace=False)
        centroids[i] = np.mean(points[random_indices], axis=0)

    return points, centroids


def euclidean_distance(point1, point2):
    return np.sqrt(np.sum((point1 - point2) ** 2))


def k_means_clustering(points, centroids, num_clusters, num_iterations=10):
    num_points = points.shape[0]
    cluster_assignments = np.zeros(num_points)

    for _ in range(num_iterations):
        for i in range(num_points):
            min_distance = float("inf")
            for k in range(num_clusters):
                dist = euclidean_distance(points[i], centroids[k])
                if dist < min_distance:
                    min_distance = dist
                    cluster_assignments[i] = k

        for k in range(num_clusters):
            cluster_points = points[cluster_assignments == k]
            if len(cluster_points) > 0:
                centroids[k] = np.mean(cluster_points, axis=0)

    return centroids, cluster_assignments


def compress_image(centroids, cluster_assignments, img):
    compressed_img = centroids[cluster_assignments.astype(int), :]
    return compressed_img.reshape(img.shape)


def main():
    img = read_image(data_path("Butterfly.png"))
    num_clusters = 6

    rng = np.random.default_rng(RNG_SEED)
    points, centroids = initialize_centroids(img, num_clusters, rng)
    centroids, cluster_assignments = k_means_clustering(points, centroids, num_clusters)
    compressed_img = compress_image(centroids, cluster_assignments, img)

    plt.imshow(compressed_img)
    plt.title(f"Compressed Image with {num_clusters} Colors")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
