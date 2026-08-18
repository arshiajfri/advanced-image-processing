import cv2
import numpy as np
import matplotlib.pyplot as plt

# Custom convolution function without built-in methods
def apply_convolution(image, kernel):
    kernel_height, kernel_width = kernel.shape
    pad_h, pad_w = kernel_height // 2, kernel_width // 2
    
    # Padding the image with zeros
    padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)
    convolved_output = np.zeros_like(image, dtype=float)
    
    # Applying convolution manually
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded_image[i:i+kernel_height, j:j+kernel_width]
            convolved_output[i, j] = np.sum(region * kernel)
    
    return convolved_output

# 1. Load high-resolution image
original_image = cv2.imread('Projects/V2/Data/Imag_03_Spot.jpg')

# 2. Downscale the image for faster processing
scale_factor = 0.5  # Adjust scaling factor as needed
small_image = cv2.resize(original_image, None, fx=scale_factor, fy=scale_factor)

# Convert to grayscale for edge detection
grayscale_image = cv2.cvtColor(small_image, cv2.COLOR_BGR2GRAY)

# 3. Edge detection using Canny
edges_detected = cv2.Canny(grayscale_image, 50, 200)

# 4. Manual Hough Transform Implementation
height, width = edges_detected.shape

# Compute diagonal length to determine accumulator size
diagonal_length = int(np.ceil(np.sqrt(height**2 + width**2)))

# Define angle resolution in degrees
angle_resolution = 1
angle_range = np.deg2rad(np.arange(0, 180, angle_resolution))  # Convert degrees to radians
num_angles = len(angle_range)

# Create Hough accumulator array
hough_accumulator = np.zeros((2 * diagonal_length, num_angles), dtype=np.int32)

# Precompute cosines and sines for efficiency
cos_values = np.cos(angle_range)
sin_values = np.sin(angle_range)

# Get edge pixel coordinates
y_coords, x_coords = np.nonzero(edges_detected)

# Optimized loop over angles instead of pixels
for angle_index in range(num_angles):
    # Compute r values for all edge pixels in vectorized form
    r_values = np.round(x_coords * cos_values[angle_index] + y_coords * sin_values[angle_index]).astype(np.int32)
    r_indices = r_values + diagonal_length  # Adjust index to avoid negative values
    np.add.at(hough_accumulator[:, angle_index], r_indices, 1)

# 5. Extract lines based on vote threshold
vote_threshold = 500  # Adjust based on the image properties
detected_lines = []
for r_idx in range(hough_accumulator.shape[0]):
    for theta_idx in range(hough_accumulator.shape[1]):
        if hough_accumulator[r_idx, theta_idx] >= vote_threshold:
            r = r_idx - diagonal_length  # Adjust r back to original scale
            theta = angle_range[theta_idx]
            detected_lines.append((r, theta, hough_accumulator[r_idx, theta_idx]))

# Sort detected lines by vote count (descending order)
detected_lines = sorted(detected_lines, key=lambda x: x[2], reverse=True)

# 6. Draw detected lines on original high-resolution image
output_image = original_image.copy()
for r_small, theta, votes in detected_lines:
    r_original = r_small / scale_factor  # Scale r back to original size
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    x0, y0 = cos_theta * r_original, sin_theta * r_original
    
    # Compute two points to extend the line
    x1, y1 = int(x0 + 1000 * (-sin_theta)), int(y0 + 1000 * (cos_theta))
    x2, y2 = int(x0 - 1000 * (-sin_theta)), int(y0 - 1000 * (cos_theta))
    
    # Draw line on image
    cv2.line(output_image, (x1, y1), (x2, y2), (0, 0, 255), 2)

# 7. Display results
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(edges_detected, cmap='gray')
plt.title('Edge Detection Result')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(output_image)
plt.title('Detected Lines on Original Image')
plt.axis('off')

plt.show()
