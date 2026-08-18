import numpy as np
import matplotlib.pyplot as plt
import cv2

# Function to read and preprocess the image
def read_image():
    img = cv2.imread('V1\Data\Butterfly.png')  # Replace with the actual path to your image
    
    # Convert the image from BGR to RGB (OpenCV uses BGR by default)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Scale pixel values to the range [0, 1]
    img = img / 255.0

    return img

# Function to initialize the centroids (means) for the K-means algorithm
def initialize_centroids(img, num_clusters):
    # Reshaping the image into a 2D matrix of points
    points = img.reshape((-1, img.shape[2]))
    num_points, num_features = points.shape

    # Array to store the centroids (means) of clusters
    centroids = np.zeros((num_clusters, num_features))

    # Randomly initialize the centroids by selecting random points
    for i in range(num_clusters):
        random_indices = np.random.choice(num_points, size=10, replace=False)
        centroids[i] = np.mean(points[random_indices], axis=0)

    return points, centroids

# Function to compute the Euclidean distance between two points
def euclidean_distance(point1, point2):
    return np.sqrt(np.sum((point1 - point2) ** 2))

# Function to perform the K-means clustering algorithm
def k_means_clustering(points, centroids, num_clusters):
    num_iterations = 10  # Number of iterations to run the K-means algorithm
    num_points = points.shape[0]

    # Array to store the cluster assignments for each point
    cluster_assignments = np.zeros(num_points)

    # K-means algorithm
    while num_iterations > 0:
        for i in range(num_points):
            # Initialize minimum distance to a large value
            min_distance = float('inf')

            # Find the closest centroid for the current point
            for k in range(num_clusters):
                dist = euclidean_distance(points[i], centroids[k])

                if dist < min_distance:
                    min_distance = dist
                    cluster_assignments[i] = k

        # Update the centroids by computing the mean of the points in each cluster
        for k in range(num_clusters):
            cluster_points = points[cluster_assignments == k]
            if len(cluster_points) > 0:
                centroids[k] = np.mean(cluster_points, axis=0)

        num_iterations -= 1

    return centroids, cluster_assignments

# Function to compress the image based on the clustering results
def compress_image(centroids, cluster_assignments, img, num_clusters):
    # Assign each pixel to its corresponding centroid
    compressed_img = centroids[cluster_assignments.astype(int), :]

    # Reshape the image back to its original dimensions (height, width, channels)
    compressed_img = compressed_img.reshape(img.shape)

    # Display the compressed image
    plt.imshow(compressed_img)
    plt.title(f"Compressed Image with {num_clusters} Colors")
    plt.axis('off')
    plt.show()

# Driver code
if __name__ == '__main__':
    # Read and preprocess the image
    img = read_image()

    # Set the number of clusters (colors) for the compression
    num_clusters = 6

    # Initialize centroids and points
    points, centroids = initialize_centroids(img, num_clusters)

    # Perform K-means clustering
    centroids, cluster_assignments = k_means_clustering(points, centroids, num_clusters)

    # Compress the image and save the result
    compress_image(centroids, cluster_assignments, img, num_clusters)
