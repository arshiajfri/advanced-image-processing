import numpy as np
import cv2
from matplotlib import pyplot as plt

# Laplacian of Gaussian (LoG) edge detection
def laplacian_of_gaussian(image, threshold=100):
    # Convert the image to grayscale if it is in color
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # LoG kernel (5x5)
    log_kernel = np.array(
        [
            [0, 0, 1, 0, 0],
            [0, 1, 2, 1, 0],
            [1, 2, -16, 2, 1],
            [0, 1, 2, 1, 0],
            [0, 0, 1, 0, 0],
        ],
        dtype=np.float32,
    )
    # Apply zero crossing after convolution with LoG kernel
    return apply_zero_cross(image, log_kernel, threshold)

# Apply zero-crossing edge detection after convolution
def apply_zero_cross(image, kernel, threshold):
    # Initialize an empty result array to store the convolution result
    conv_result = np.empty(image.shape, dtype=np.float32)

    # Perform convolution operation
    def convolution(i, j, result, kern):
        # Sum of element-wise multiplication between image patch and kernel
        conv_result[i, j] = np.sum(np.multiply(np.asfarray(result), kern))

    # Apply convolution to the image using a sliding window
    sliding_window(image, kernel, convolution)

    # Save the raw Laplacian of Gaussian response (before zero-crossing)
    log_image = conv_result.copy()

    # Initialize an empty array to store final edge detection result
    edge_output = np.empty(conv_result.shape, dtype=np.uint8)

    # Thresholding function for edge detection using zero-crossing
    def thresholding(i, j, result, kern):
        center = conv_result[i, j]
        edge_output[i, j] = 255  # Initially mark pixel as edge (white)
        # Detect zero-crossing in positive direction
        if center > threshold:
            if np.count_nonzero(result < -threshold) > 0:
                edge_output[i, j] = 0  # Mark as non-edge (black)
        # Detect zero-crossing in negative direction
        elif center < -threshold:
            if np.count_nonzero(result > threshold) > 0:
                edge_output[i, j] = 0  # Mark as non-edge (black)

    # Apply zero-crossing thresholding to the convolution result
    sliding_window(conv_result, np.ones((3, 3), dtype=np.uint8), thresholding)
    
    # Return both the raw LoG response and final edge-detected image
    return log_image, edge_output

# Sliding window function to apply convolution and thresholding across the image
def sliding_window(image, kernel, function):
    # Calculate the offset based on kernel size (for centering)
    offset = np.divide(np.subtract(kernel.shape, 1), 2).astype(int)
    for i, j in np.ndindex(image.shape):
        # Define the region of the image that corresponds to the kernel size
        i1, j1 = np.fmax(np.subtract((i, j), offset), (0, 0)).astype(int)
        i2, j2 = np.fmin(np.add((i + 1, j + 1), offset), image.shape).astype(int)
        region = image[i1:i2, j1:j2]  # Extract image patch
        # Calculate the region of the kernel that overlaps with the image patch
        k1 = np.add(np.subtract((i1, j1), (i, j)), offset)
        k2 = np.add(region.shape, k1)
        kernel_region = kernel[k1[0]:k2[0], k1[1]:k2[1]]
        # Apply the provided function (convolution or thresholding) to the region
        function(i, j, region, kernel_region)

# Load the input image in grayscale mode
image = cv2.imread("V2\Data\IMG_5879.JPG", cv2.IMREAD_GRAYSCALE)

# Apply Laplacian of Gaussian edge detection
log_image, log_edges = laplacian_of_gaussian(image)

# Display the results using matplotlib
plt.figure(figsize=(12, 5))

# Original Image
plt.subplot(1, 3, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

# LoG Response (Before Zero-Crossing)
plt.subplot(1, 3, 2)
plt.imshow(log_image, cmap="gray")
plt.title("Laplacian of Gaussian Response")
plt.axis("off")

# LoG Edges (After Zero-Crossing)
plt.subplot(1, 3, 3)
plt.imshow(log_edges, cmap="gray")
plt.title("Edge Detection Using Zero-Crossing")
plt.axis("off")

# Show the plots
plt.show()