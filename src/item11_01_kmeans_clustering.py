"""Item 11: K-Means color clustering / quantization, implemented from scratch
(no sklearn.cluster.KMeans or cv2.kmeans).

Treats every pixel as a point in RGB color space and partitions those
points into K clusters via Lloyd's algorithm: repeatedly (1) assign
each point to its nearest of K centroids, then (2) recompute each
centroid as the mean of the points currently assigned to it. Replacing
every pixel with its cluster's centroid color yields a K-color
quantized ("posterized") version of the image -- a classic
unsupervised-learning application in image compression/simplification.
"""

import numpy as np
import matplotlib.pyplot as plt
import cv2

from common.paths import data_path

RNG_SEED = 42  # Fixed seed so centroid initialization is reproducible.


def read_image(path):
    """Load an image as RGB float pixels scaled to [0, 1].

    Args:
        path: Path to the source image.

    Returns:
        A (H, W, 3) float array in [0, 1].
    """
    img = cv2.imread(str(path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img / 255.0


def initialize_centroids(img, num_clusters, rng):
    """Seed each cluster centroid as the mean of 10 randomly-sampled pixels.

    Averaging a small random sample (rather than using a single random
    pixel) gives each initial centroid a slightly more representative
    starting color and reduces the odds of an outlier pixel producing
    a degenerate initial cluster.

    Args:
        img: Source image as returned by :func:`read_image`.
        num_clusters: Number of clusters K.
        rng: A seeded ``numpy.random.Generator``, for reproducible
            initialization.

    Returns:
        A 2-tuple ``(points, centroids)``: the image reshaped to
        (num_pixels, 3), and the initial (K, 3) centroid array.
    """
    points = img.reshape((-1, img.shape[2]))
    num_points, num_features = points.shape

    centroids = np.zeros((num_clusters, num_features))
    for i in range(num_clusters):
        random_indices = rng.choice(num_points, size=10, replace=False)
        centroids[i] = np.mean(points[random_indices], axis=0)

    return points, centroids


def euclidean_distance(point1, point2):
    """Euclidean distance between two points in feature space (here, RGB color space)."""
    return np.sqrt(np.sum((point1 - point2) ** 2))


def k_means_clustering(points, centroids, num_clusters, num_iterations=10):
    """Run Lloyd's algorithm: alternate nearest-centroid assignment and centroid recomputation.

    Args:
        points: (num_points, num_features) array of data points.
        centroids: Initial (num_clusters, num_features) centroid array
            (from :func:`initialize_centroids`); updated in place.
        num_clusters: Number of clusters K.
        num_iterations: Fixed number of assign/update iterations to
            run (no convergence check -- a simple, deterministic
            stopping rule).

    Returns:
        A 2-tuple ``(centroids, cluster_assignments)``: the final
        centroid positions, and each point's assigned cluster index.
    """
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
    """Replace every pixel with its assigned cluster's centroid color.

    Args:
        centroids: Final (K, 3) centroid array.
        cluster_assignments: Per-pixel cluster index, as returned by
            :func:`k_means_clustering`.
        img: Original image, used only for its shape.

    Returns:
        A (H, W, 3) quantized image using only K distinct colors.
    """
    compressed_img = centroids[cluster_assignments.astype(int), :]
    return compressed_img.reshape(img.shape)


def main():
    """Cluster the sample image's pixels into 6 colors and display the result."""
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
