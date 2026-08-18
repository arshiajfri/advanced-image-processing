import cv2
import numpy as np
import matplotlib.pyplot as plt

def isodata(data, initial_k=3, max_iter=10, split_threshold=500.0, merge_threshold=10.0, min_cluster_size=50):
    # Randomly initialize the cluster centers
    indices = np.random.choice(len(data), initial_k, replace=False)
    centers = data[indices].astype(np.float32)
    
    for iteration in range(max_iter):
        # Step 1: Assignment - Assign each pixel to the nearest cluster center
        distances = np.linalg.norm(data[:, np.newaxis] - centers, axis=2)  # Shape: (n_samples, n_centers)
        assignments = np.argmin(distances, axis=1)
        
        # Step 2: Update - Calculate the new centers and variance of each cluster
        new_centers = []
        cluster_variances = []
        for i in range(len(centers)):
            points = data[assignments == i]
            if len(points) == 0:
                continue  # Skip empty clusters
            new_center = np.mean(points, axis=0)
            new_centers.append(new_center)
            # Calculate variance as the mean squared distance from the center
            variance = np.mean(np.sum((points - new_center) ** 2, axis=1))
            cluster_variances.append(variance)
        
        centers = np.array(new_centers)
        print(f"Iteration {iteration+1}: Number of clusters = {len(centers)}")
        
        # Step 3: Split - Split clusters with high variance
        centers_after_split = []
        for i, center in enumerate(centers):
            points = data[assignments == i]
            if len(points) < min_cluster_size:
                centers_after_split.append(center)
                continue
            variance = cluster_variances[i]
            if variance > split_threshold:
                # Find the dimension with the highest standard deviation
                stds = np.std(points, axis=0)
                max_dim = np.argmax(stds)
                delta = stds[max_dim] / 2.0
                # Create two new centers by modifying the max_dim dimension
                center1 = center.copy()
                center2 = center.copy()
                center1[max_dim] += delta
                center2[max_dim] -= delta
                centers_after_split.append(center1)
                centers_after_split.append(center2)
            else:
                centers_after_split.append(center)
        centers = np.array(centers_after_split)

        # Step 4: Merge - Merge clusters that are too close to each other
        merged_flag = [False] * len(centers)
        final_centers = []
        for i in range(len(centers)):
            if merged_flag[i]:
                continue
            for j in range(i + 1, len(centers)):
                if merged_flag[j]:
                    continue
                if np.linalg.norm(centers[i] - centers[j]) < merge_threshold:
                    # Merge clusters by averaging their centers
                    centers[i] = (centers[i] + centers[j]) / 2.0
                    merged_flag[j] = True
            final_centers.append(centers[i])
        centers = np.array(final_centers)
    
    # Final assignment of pixels to their nearest cluster center
    distances = np.linalg.norm(data[:, np.newaxis] - centers, axis=2)
    final_assignments = np.argmin(distances, axis=1)
    
    return final_assignments, centers

def main():
    """
    The main function for loading the image, applying ISODATA clustering, and displaying results.
    """
    # Load the image (replace "input_image.jpg" with the actual path to your image)
    image = cv2.imread("V1\Data\Butterfly.png")
    if image is None:
        print("Image not found.")
        return

    # Convert the image from BGR to RGB for correct visualization with matplotlib
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Reshape the image to a 2D array of pixels (each pixel has 3 color channels)
    pixel_data = image_rgb.reshape((-1, 3))
    pixel_data = np.float32(pixel_data)
    
    # Apply the ISODATA algorithm for clustering the pixels
    assignments, centers = isodata(pixel_data,
                                     initial_k=3,            # Initial number of clusters
                                     max_iter=5,             # Maximum number of iterations
                                     split_threshold=2000.0, # Threshold for splitting clusters
                                     merge_threshold=20.0,  # Threshold for merging clusters
                                     min_cluster_size=2000) # Minimum number of pixels for splitting
    
    # Reconstruct the segmented image using the final cluster centers
    segmented_data = np.array([centers[i] for i in assignments])
    segmented_image = segmented_data.reshape(image_rgb.shape).astype(np.uint8)
    
    # Display the original and segmented images
    plt.figure(figsize=(10, 5))
    
    # Original Image
    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(image_rgb)
    plt.axis("off")
    
    # ISODATA Segmented Image
    plt.subplot(1, 2, 2)
    plt.title("ISODATA Segmented Image")
    plt.imshow(segmented_image)
    plt.axis("off")
    
    plt.show()

if __name__ == "__main__":
    main()
