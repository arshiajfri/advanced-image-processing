import numpy as np
import cv2
import matplotlib.pyplot as plt

def binary_dilation(image, kernel):
    img_height, img_width = image.shape
    kernel_height, kernel_width = kernel.shape

    # Calculate padding needed based on the kernel size
    pad_h = kernel_height // 2
    pad_w = kernel_width // 2

    # Create an empty image to store the dilated result, with the same size as the input image
    dilated_image = np.zeros_like(image)

    # Iterate over all pixels in the image, considering padding
    for i in range(pad_h, img_height - pad_h):
        for j in range(pad_w, img_width - pad_w):
            # Extract the region of the image covered by the kernel
            region = image[i - pad_h : i + pad_h + 1, j - pad_w : j + pad_w + 1]
            
            # If any pixel under the kernel is 1, set the center pixel of the region to 255 (white)
            if np.any(region[kernel == 1]):
                dilated_image[i, j] = 255  # 255 for white in binary image

    return dilated_image

# Load a binary image (convert to grayscale and threshold it if necessary)
image_path = 'V1\Data\circles.png'  # Replace with your image path
image = cv2.imread(image_path, 0)  # Read image as grayscale
image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)[1]  # Convert to binary image (0 or 255)

# Define the kernel (e.g., a 3x3 square kernel)
kernel = np.array([[1, 1, 1],
                   [1, 1, 1],
                   [1, 1, 1]], dtype=np.uint8)

# Apply the binary dilation operation
dilated_result = binary_dilation(image, kernel)

# Plot the original and dilated images side by side
plt.figure(figsize=(10, 5))

# Original image
plt.subplot(1, 2, 1)
plt.title("Original Binary Image")
plt.imshow(image, cmap='gray')
plt.axis('off')

# Dilated image
plt.subplot(1, 2, 2)
plt.title("Dilated Binary Image")
plt.imshow(dilated_result, cmap='gray')
plt.axis('off')

plt.show()
