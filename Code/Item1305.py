import numpy as np
import cv2
import matplotlib.pyplot as plt

def parse_ternary_kernel(kernel):
    S1 = []
    S2 = []
    rows, cols = kernel.shape
    center_r, center_c = rows // 2, cols // 2

    for r in range(rows):
        for c in range(cols):
            val = kernel[r, c]
            dr = r - center_r
            dc = c - center_c
            if val == 1:
                S1.append((dr, dc))
            elif val == 0:
                S2.append((dr, dc))
    return S1, S2

def erosion_with_coords(image, coords):
    h, w = image.shape
    output = np.zeros_like(image)
    bin_image = (image // 255).astype(np.uint8)

    for r in range(h):
        for c in range(w):
            match = True
            for (dr, dc) in coords:
                rr = r + dr
                cc = c + dc
                if rr < 0 or rr >= h or cc < 0 or cc >= w or (bin_image[rr, cc] == 0):
                    match = False
                    break
            if match:
                output[r, c] = 255 

    return output

def hit_or_miss_ternary(image, kernel):
    S1, S2 = parse_ternary_kernel(kernel)
    complement = 255 - image
    erosion1 = erosion_with_coords(image, S1)
    erosion2 = erosion_with_coords(complement, S2)
    
    result = np.logical_and(erosion1 > 0, erosion2 > 0).astype(np.uint8) * 255
    return result

image_path = r'v1\Data\rect.png'  # Replace with your image path
image = cv2.imread(image_path, 0)  # Read the image as grayscale
_, image_bin = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)  # Convert to binary image (0 or 255)

# ---- Define kernels for detecting corners (top-left, top-right, bottom-left, bottom-right) ----
# Top-left corner
kernel_tl = np.array([
    [ -1,  1, -1],
    [ 1,  1, 0],
    [-1, 0, 0]
], dtype=np.int8)

# Top-right corner
kernel_tr = np.array([
    [ -1, 1,  -1],
    [ 0, 1,  1],
    [ 0, 0, -1]
], dtype=np.int8)

# Bottom-left corner
kernel_bl = np.array([
    [-1, 0, 0],
    [ 1,  1, 0],
    [ -1,  1, -1]
], dtype=np.int8)

# Bottom-right corner
kernel_br = np.array([
    [ 0, 0, -1],
    [ 0, 1,  1],
    [ -1, 1,  -1]
], dtype=np.int8)

# ---- Apply the Hit-or-Miss transform for each corner kernel ----
corners_tl = hit_or_miss_ternary(image_bin, kernel_tl)
corners_tr = hit_or_miss_ternary(image_bin, kernel_tr)
corners_bl = hit_or_miss_ternary(image_bin, kernel_bl)
corners_br = hit_or_miss_ternary(image_bin, kernel_br)

# ---- Combine all corner results using logical OR ----
corners_all = np.logical_or.reduce([
    corners_tl > 0,
    corners_tr > 0,
    corners_bl > 0,
    corners_br > 0
]).astype(np.uint8) * 255

# ---- Display the results ----
plt.figure(figsize=(12, 6))

# Original binary image
plt.subplot(2, 3, 1)
plt.title("Original Binary Image")
plt.imshow(image_bin, cmap='gray')
plt.axis('off')

# Top-left corners
plt.subplot(2, 3, 2)
plt.title("Top-Left Corners")
plt.imshow(corners_tl, cmap='gray')
plt.axis('off')

# Top-right corners
plt.subplot(2, 3, 3)
plt.title("Top-Right Corners")
plt.imshow(corners_tr, cmap='gray')
plt.axis('off')

# Bottom-left corners
plt.subplot(2, 3, 4)
plt.title("Bottom-Left Corners")
plt.imshow(corners_bl, cmap='gray')
plt.axis('off')

# Bottom-right corners
plt.subplot(2, 3, 5)
plt.title("Bottom-Right Corners")
plt.imshow(corners_br, cmap='gray')
plt.axis('off')

# All corners combined
plt.subplot(2, 3, 6)
plt.title("All Corners Combined (OR)")
plt.imshow(corners_all, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()