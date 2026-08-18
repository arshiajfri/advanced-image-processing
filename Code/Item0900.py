import numpy as np
import cv2
from matplotlib import pyplot as plt

def gaussian_kernel(sigma):
    """
    Generate Gaussian kernel using the given sigma parameter.
    The kernel size is determined by 6*sigma + 1.
    """
    size = int(6 * sigma) + 1
    # Ensure the kernel size is odd
    if size % 2 == 0:
        size += 1
    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    sum_val = 0.0

    # Calculate each element of the kernel using the Gaussian formula
    for i in range(size):
        for j in range(size):
            x = i - center
            y = j - center
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
            sum_val += kernel[i, j]
    # Normalize the kernel so that the sum of its elements is 1
    kernel /= sum_val
    return kernel

def convolve(image, kernel):
    """
    Convolution of the image with the given kernel.
    This function implements convolution manually using nested loops.
    """
    img_h, img_w = image.shape
    k_h, k_w = kernel.shape
    pad_h = k_h // 2
    pad_w = k_w // 2

    # Pad the image with zeros
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)
    output = np.zeros_like(image, dtype=np.float32)

    # Perform convolution manually
    for i in range(img_h):
        for j in range(img_w):
            # Extract the corresponding region from the padded image
            region = padded[i:i+k_h, j:j+k_w]
            # Element-wise multiplication and summation
            output[i, j] = np.sum(region * kernel)
    return output

def dog_operator(image, sigma1, sigma2):
    """
    Implementation of the Difference of Gaussian (DoG) operator.
    The image is blurred with two Gaussian kernels with different sigmas and their difference is computed.
    """
    # Generate Gaussian kernels for two different sigma values
    kernel1 = gaussian_kernel(sigma1)
    kernel2 = gaussian_kernel(sigma2)

    # Convolve the image with the two Gaussian kernels
    blurred1 = convolve(image, kernel1)
    blurred2 = convolve(image, kernel2)

    # Compute the difference of the two blurred images
    dog = blurred1 - blurred2
    return dog

def zero_cross(image, threshold):
    """
    Apply zero-crossing detection on the image. Zero-crossing occurs when the sign of the values 
    in the image changes from positive to negative or vice versa.
    """
    # Initialize the edge output (binary image)
    edge_output = np.zeros_like(image, dtype=np.uint8)

    # Iterate through the image and check for zero-crossing
    for i in range(1, image.shape[0] - 1):
        for j in range(1, image.shape[1] - 1):
            # Check the center pixel and its neighbors for zero-crossing
            if (image[i, j] > threshold and
                (image[i-1, j] < -threshold or image[i+1, j] < -threshold or
                 image[i, j-1] < -threshold or image[i, j+1] < -threshold)):
                edge_output[i, j] = 255  # Edge detected (white)
            elif (image[i, j] < -threshold and
                (image[i-1, j] > threshold or image[i+1, j] > threshold or
                 image[i, j-1] > threshold or image[i, j+1] > threshold)):
                edge_output[i, j] = 255  # Edge detected (white)

    return edge_output

if __name__ == "__main__":
    # Load the image in grayscale
    img = cv2.imread('V2\Data\IMG_5879.JPG', 0)  # Replace with your image path
    if img is None:
        print("Error loading image!")
        exit(1)

    # Define sigma values for the two Gaussian filters
    sigma1 = 1
    sigma2 = 40

    # Apply the Difference of Gaussian operator to the image
    dog_img = dog_operator(img, sigma1, sigma2)

    # Normalize the output image for display (adjust pixel range to 0-255)
    dog_img_norm = cv2.normalize(dog_img, None, 0, 255, cv2.NORM_MINMAX)
    dog_img_norm = dog_img_norm.astype(np.uint8)

    # Apply zero-crossing detection to the DoG result
    zero_crossed_edges = zero_cross(dog_img, threshold=10)

    # Display the results
    plt.figure(figsize=(12, 5))

    # Original Image
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")

    # Difference of Gaussian (DoG) Result
    plt.subplot(1, 3, 2)
    plt.imshow(cv2.cvtColor(dog_img_norm, cv2.COLOR_BGR2RGB), cmap='gray')
    plt.title("Difference of Gaussian (DoG)")
    plt.axis("off")

    # Zero-Crossing Edges (After DoG)
    plt.subplot(1, 3, 3)
    plt.imshow(zero_crossed_edges, cmap='gray')
    plt.title("Zero-Crossing Edges")
    plt.axis("off")

    plt.show()