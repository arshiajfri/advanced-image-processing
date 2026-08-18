import numpy as np
import cv2
import matplotlib.pyplot as plt

# Function to generate a Gaussian kernel
def gaussian_kernel(size, sigma):
    """
    Generate a Gaussian kernel of size 'size x size' with standard deviation 'sigma'.
    """
    ax = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(- (xx**2 + yy**2) / (2. * sigma**2))
    return kernel / np.sum(kernel)

# Function to apply convolution on an image using a given kernel
def apply_kernel(img, kernel):
    """
    Apply convolution on an image using the provided kernel.
    Padding is used to maintain the original image size.
    """
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    # Pad the image using 'edge' mode
    padded_img = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
    output = np.zeros_like(img, dtype=float)
    
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded_img[i:i+kh, j:j+kw]
            output[i, j] = np.sum(region * kernel)
    return output

# Main function implementing the Canny edge detector
def canny_edge_detector(img, weak_th=None, strong_th=None): 
    """
    Canny edge detection algorithm.
    First, the image is converted to grayscale, smoothed with a Gaussian filter,
    and gradients are calculated using the Sobel filter. Non-Maximum Suppression
    and Double Thresholding are applied to detect edges.
    """
    # Convert the image to grayscale
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian filter to reduce noise
    g_kernel = gaussian_kernel(5, 1.4)
    img = apply_kernel(img, g_kernel)
    
    # Sobel kernels for edge detection in x and y directions
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]])
    sobel_y = np.array([[ 1,  2,  1],
                        [ 0,  0,  0],
                        [-1, -2, -1]])
    
    # Convert image to float32 for better accuracy in calculations
    img_float = img.astype(np.float32)
    # Apply convolution to calculate gradients in the x and y directions
    gx = apply_kernel(img_float, sobel_x)
    gy = apply_kernel(img_float, sobel_y)
    
    # Calculate gradient magnitude and direction
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx) * (180 / np.pi)  # Convert angle to degrees

    # Set weak and strong thresholds for double thresholding
    mag_max = np.max(mag)
    if not weak_th:
        weak_th = mag_max * 0.1
    if not strong_th:
        strong_th = mag_max * 0.5

    height, width = img.shape

    # Apply Non-Maximum Suppression (NMS) to thin out the edges
    for i_x in range(width): 
        for i_y in range(height): 
            grad_ang = ang[i_y, i_x]
            grad_ang = abs(grad_ang-180) if abs(grad_ang) > 180 else abs(grad_ang)
            
            # Check neighboring pixels based on the gradient direction
            if grad_ang <= 22.5: 
                neighb_1_x, neighb_1_y = i_x-1, i_y 
                neighb_2_x, neighb_2_y = i_x+1, i_y 
            elif grad_ang > 22.5 and grad_ang <= (22.5 + 45): 
                neighb_1_x, neighb_1_y = i_x-1, i_y-1
                neighb_2_x, neighb_2_y = i_x+1, i_y+1
            elif grad_ang > (22.5 + 45) and grad_ang <= (22.5 + 90): 
                neighb_1_x, neighb_1_y = i_x, i_y-1
                neighb_2_x, neighb_2_y = i_x, i_y+1
            elif grad_ang > (22.5 + 90) and grad_ang <= (22.5 + 135): 
                neighb_1_x, neighb_1_y = i_x-1, i_y+1
                neighb_2_x, neighb_2_y = i_x+1, i_y-1
            elif grad_ang > (22.5 + 135) and grad_ang <= (22.5 + 180): 
                neighb_1_x, neighb_1_y = i_x-1, i_y 
                neighb_2_x, neighb_2_y = i_x+1, i_y

            # Remove pixels that are not local maxima (not part of an edge)
            if 0 <= neighb_1_x < width and 0 <= neighb_1_y < height: 
                if mag[i_y, i_x] < mag[neighb_1_y, neighb_1_x]: 
                    mag[i_y, i_x] = 0
                    continue

            if 0 <= neighb_2_x < width and 0 <= neighb_2_y < height: 
                if mag[i_y, i_x] < mag[neighb_2_y, neighb_2_x]: 
                    mag[i_y, i_x] = 0

    # Initialize an array to classify pixels for double thresholding
    edge_class = np.zeros_like(img)
    
    # Apply double thresholding
    for i_x in range(width): 
        for i_y in range(height): 
            grad_mag = mag[i_y, i_x] 
            if grad_mag < weak_th: 
                mag[i_y, i_x] = 0
            elif strong_th > grad_mag >= weak_th: 
                edge_class[i_y, i_x] = 1
            else: 
                edge_class[i_y, i_x] = 2

    # Return the final edge-detected image (gradient magnitude after non-maximum suppression)
    return mag

# Load the image
img = cv2.imread('V2\Data\IMG_5879.JPG') 

# Apply the Canny edge detection
canny_edges = canny_edge_detector(img) 

# Display the results
plt.figure(figsize=(12, 5))

# Original Image
plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

# Canny Edge Detection Result
plt.subplot(1, 2, 2)
plt.imshow(canny_edges, cmap='gray')
plt.title("Canny Edges Detection")
plt.axis("off")

plt.show()
