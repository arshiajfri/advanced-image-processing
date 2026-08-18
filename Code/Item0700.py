import cv2
import numpy as np
import matplotlib.pyplot as plt

def gaussian_filter(sigma):
    """
    Create a 2D Gaussian kernel with the given sigma.
    """
    ksize = int(6 * sigma + 1)
    if ksize % 2 == 0:
        ksize += 1
    ax = np.linspace(-(ksize // 2), (ksize // 2), ksize)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= np.sum(kernel)
    return kernel

def build_gaussian_pyramid(img, num_octaves=2, num_scales=3, sigma_init=1.6):
    """
    Build a multi-octave Gaussian pyramid:
    - Each octave is downsampled by a factor of 0.5 from the previous image.
    - Each octave includes (num_scales + 3) Gaussian levels (3 extra levels to build DoG).
    """
    pyramid = []
    k = 2 ** (1.0 / num_scales)
    
    current_image = img.copy()
    for o in range(num_octaves):
        octave_images = []
        # In each octave, we use consecutive sigma values to generate multiple scales:
        sigmas = [sigma_init * (k ** i) for i in range(num_scales + 3)]
        
        for s in sigmas:
            effective_sigma = s * (2**o)  # Effective sigma based on the octave index
            kernel = gaussian_filter(effective_sigma)
            blurred = cv2.filter2D(current_image, -1, kernel)
            octave_images.append(blurred)
        
        pyramid.append(octave_images)
        
        # Downsample for the next octave
        downsampled = cv2.resize(
            current_image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST
        )
        current_image = downsampled
        
    return pyramid

def build_DoG_pyramid(gauss_pyramid, num_scales=3):
    """
    Build the Difference of Gaussian (DoG) pyramid for each octave.
    Each octave has (num_scales + 3) Gaussian images, leading to (num_scales + 2) DoG images.
    """
    DoG_pyramid = []
    for octave_images in gauss_pyramid:
        DoG_octave = []
        for i in range(len(octave_images) - 1):
            DoG_octave.append(octave_images[i+1] - octave_images[i])
        DoG_pyramid.append(DoG_octave)
    return DoG_pyramid

def find_keypoints(DoG_pyramid, num_scales=3, contrast_thresh=0.04, edge_thresh=10):
    """
    Detect keypoints in each octave's DoG:
    - Search for local maxima/minima in adjacent scales.
    - Discard low-contrast points (contrast_thresh).
    - Discard edge-like points (edge_thresh) using approximate Hessian determinant.
    """
    keypoints = []  # list of (x, y, octave_index, scale_index)
    for o_idx, DoG_octave in enumerate(DoG_pyramid):
        for s_idx in range(1, len(DoG_octave) - 1):
            dog_prev = DoG_octave[s_idx - 1]
            dog_curr = DoG_octave[s_idx]
            dog_next = DoG_octave[s_idx + 1]
            h, w = dog_curr.shape
            
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    val = dog_curr[y, x]
                    # Contrast threshold
                    if abs(val) < contrast_thresh:
                        continue
                    
                    # Check neighbors
                    patch_prev = dog_prev[y-1:y+2, x-1:x+2]
                    patch_curr = dog_curr[y-1:y+2, x-1:x+2]
                    patch_next = dog_next[y-1:y+2, x-1:x+2]
                    neighbors = np.concatenate((
                        patch_prev.flatten(),
                        patch_curr.flatten(),
                        patch_next.flatten()
                    ))
                    center_index = len(neighbors)//2
                    neighbors = np.delete(neighbors, center_index)  # remove the central pixel
                    
                    # Check if it's a local maximum/minimum
                    if (val > np.max(neighbors)) or (val < np.min(neighbors)):
                        # Remove edge-like points using Hessian trace/determinant
                        dx = (dog_curr[y, x+1] - dog_curr[y, x-1]) / 2.0
                        dy = (dog_curr[y+1, x] - dog_curr[y-1, x]) / 2.0
                        dxx = dog_curr[y, x+1] - 2.0*dog_curr[y, x] + dog_curr[y, x-1]
                        dyy = dog_curr[y+1, x] - 2.0*dog_curr[y, x] + dog_curr[y-1, x]
                        dxy = (
                            (dog_curr[y+1, x+1] - dog_curr[y+1, x-1]) -
                            (dog_curr[y-1, x+1] - dog_curr[y-1, x-1])
                        ) / 4.0
                        det = dxx*dyy - (dxy**2)
                        trace = dxx + dyy
                        # trace^2 / det < (edge_thresh + 1)^2
                        if det > 0 and (trace**2 / det) < (edge_thresh + 1)**2:
                            keypoints.append((x, y, o_idx, s_idx))
                            
    return keypoints

def assign_orientations(gauss_pyramid, keypoints, num_scales=3):
    """
    Assign one or more principal orientations to each keypoint:
    - Compute gradients around the keypoint.
    - Build a 36-bin orientation histogram.
    - If the second-strongest peak is near the main peak, add a new keypoint with that orientation.
    """
    oriented_keypoints = []
    radius = 8
    num_bins = 36
    for (x, y, o_idx, s_idx) in keypoints:
        img_blur = gauss_pyramid[o_idx][s_idx+1]
        h, w = img_blur.shape
        
        if x < radius or x >= (w - radius) or y < radius or y >= (h - radius):
            continue
        
        region = img_blur[y-radius:y+radius+1, x-radius:x+radius+1]
        
        gx = cv2.Sobel(region, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(region, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        ori = np.arctan2(gy, gx)
        
        hist, bin_edges = np.histogram(ori, bins=num_bins, range=(-np.pi, np.pi), weights=mag)
        main_idx = np.argmax(hist)
        main_angle = bin_edges[main_idx]
        
        # Main orientation
        oriented_keypoints.append((x, y, o_idx, s_idx, main_angle))
        
        # If the second peak is close to the main peak, add a new keypoint with that orientation
        peak_val = hist[main_idx]
        hist[main_idx] = 0
        second_idx = np.argmax(hist)
        if hist[second_idx] > 0.8 * peak_val:
            second_angle = bin_edges[second_idx]
            oriented_keypoints.append((x, y, o_idx, s_idx, second_angle))
    
    return oriented_keypoints

def compute_descriptors(gauss_pyramid, oriented_keypoints, num_scales=3):
    """
    Compute the 128-dimensional SIFT descriptor:
    - Divide the 16×16 window into 4×4 cells.
    - Each cell: 8-bin orientation histogram.
    - Perform 2-step normalization (Clip and re-normalize).
    """
    descriptors = []
    window_size = 16
    cell_size = 4
    num_bins = 8
    alpha_clip = 0.2  # clipping threshold
    
    for (x, y, o_idx, s_idx, angle) in oriented_keypoints:
        img_blur = gauss_pyramid[o_idx][s_idx+1]
        h, w = img_blur.shape
        half_win = window_size // 2
        
        if x < half_win or x >= (w - half_win) or y < half_win or y >= (h - half_win):
            continue
        
        region = img_blur[y-half_win:y+half_win, x-half_win:x+half_win]
        
        gx = cv2.Sobel(region, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(region, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        ori = np.arctan2(gy, gx)
        
        # Rotation compensation
        ori = ori - angle
        ori = (ori + np.pi) % (2.0*np.pi) - np.pi
        
        descriptor = []
        for i in range(0, window_size, cell_size):
            for j in range(0, window_size, cell_size):
                cell_mag = mag[i:i+cell_size, j:j+cell_size]
                cell_ori = ori[i:i+cell_size, j:j+cell_size]
                hist_cell, _ = np.histogram(
                    cell_ori,
                    bins=num_bins,
                    range=(-np.pi, np.pi),
                    weights=cell_mag
                )
                descriptor.extend(hist_cell.tolist())
        
        descriptor = np.array(descriptor, dtype=np.float32)
        # Initial normalization
        norm_desc = np.linalg.norm(descriptor)
        if norm_desc > 1e-7:
            descriptor /= norm_desc
        # Clipping
        descriptor = np.clip(descriptor, 0, alpha_clip)
        # Re-normalize
        norm_desc = np.linalg.norm(descriptor)
        if norm_desc > 1e-7:
            descriptor /= norm_desc
        
        descriptors.append(((x, y, o_idx, s_idx, angle), descriptor))
    return descriptors

def match_features(descs1, descs2, ratio=0.75):
    """
    Feature matching using Lowe's ratio test.
    descs1, descs2: [(kp_info), descriptor_vector]
    """
    matches = []
    for i, (kp1, d1) in enumerate(descs1):
        best_distance = float('inf')
        second_best = float('inf')
        best_j = -1
        for j, (kp2, d2) in enumerate(descs2):
            dist = np.linalg.norm(d1 - d2)
            if dist < best_distance:
                second_best = best_distance
                best_distance = dist
                best_j = j
            elif dist < second_best:
                second_best = dist
        
        if best_distance < ratio * second_best:
            matches.append((i, best_j, best_distance))
    return matches

# Read images (grayscale)
img1_original = cv2.imread('V1/Data/Eiffel3.jpg', cv2.IMREAD_GRAYSCALE)
img2_original = cv2.imread('V1/Data/Eiffel4.jpg', cv2.IMREAD_GRAYSCALE)
if img1_original is None or img2_original is None:
    print("Error loading images.")
    exit()

# Convert to float32 in [0,1]
imgf1 = np.float32(img1_original) / 255.0
imgf2 = np.float32(img2_original) / 255.0

# Build Gaussian and DoG pyramids
num_octaves = 2
num_scales = 3
pyr1 = build_gaussian_pyramid(imgf1, num_octaves, num_scales, sigma_init=1.6)
pyr2 = build_gaussian_pyramid(imgf2, num_octaves, num_scales, sigma_init=1.6)

dog_pyr1 = build_DoG_pyramid(pyr1, num_scales)
dog_pyr2 = build_DoG_pyramid(pyr2, num_scales)

# Detect keypoints
keypoints1 = find_keypoints(dog_pyr1, num_scales, contrast_thresh=0.04, edge_thresh=10)
keypoints2 = find_keypoints(dog_pyr2, num_scales, contrast_thresh=0.04, edge_thresh=10)

# Compute orientations
oriented_kps1 = assign_orientations(pyr1, keypoints1, num_scales)
oriented_kps2 = assign_orientations(pyr2, keypoints2, num_scales)

# Compute descriptors
descs1 = compute_descriptors(pyr1, oriented_kps1, num_scales)
descs2 = compute_descriptors(pyr2, oriented_kps2, num_scales)

# Match features
raw_matches = match_features(descs1, descs2, ratio=0.75)
# Sort matches and pick top 30
raw_matches = sorted(raw_matches, key=lambda m: m[2])
top_matches_custom = raw_matches[:500]

# Create a combined image to draw matches
img1_color = cv2.cvtColor(img1_original, cv2.COLOR_GRAY2BGR)
img2_color = cv2.cvtColor(img2_original, cv2.COLOR_GRAY2BGR)
h1, w1 = img1_color.shape[:2]
h2, w2 = img2_color.shape[:2]
combined_h = max(h1, h2)
combined_w = w1 + w2
combined = np.zeros((combined_h, combined_w, 3), dtype=np.uint8)
combined[:h1, :w1] = img1_color
combined[:h2, w1:w1+w2] = img2_color

# Draw matches in a nicer style (random color for each match)
rng = np.random.default_rng(seed=42)  # stable random color generation
for (i, j, dist) in top_matches_custom:
    (x1, y1, o1, s1, a1), _ = descs1[i]
    (x2, y2, o2, s2, a2), _ = descs2[j]
    pt1 = (int(x1), int(y1))
    pt2 = (int(x2 + w1), int(y2))
    
    color = (
        int(rng.integers(0, 256)),
        int(rng.integers(0, 256)),
        int(rng.integers(0, 256))
    )
    cv2.circle(combined, pt1, 4, color, -1)
    cv2.circle(combined, pt2, 4, color, -1)
    cv2.line(combined, pt1, pt2, color, 1)

# Final display
plt.figure(figsize=(12, 8))
plt.imshow(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
plt.title("Custom SIFT Feature Matches")
plt.axis("off")
plt.show()
