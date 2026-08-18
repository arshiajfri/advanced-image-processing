"""Item 7: SIFT implemented from scratch (no cv2.SIFT_create() or similar).

Builds a Gaussian pyramid, a Difference-of-Gaussians pyramid, detects
scale-space extrema with contrast/edge (Hessian) rejection, assigns
keypoint orientations, computes 128-D descriptors, and matches two
images with Lowe's ratio test.

The assignment's suggested test pair is two photos of the Eiffel
Tower; those images are not bundled with this repo (see
Data/README.md), so pass your own pair with --image1/--image2, or
place Eiffel3.jpg / Eiffel4.jpg in Data/ and run with no arguments.
"""

import argparse

import cv2
import numpy as np
import matplotlib.pyplot as plt

from common.paths import data_path


def gaussian_filter(sigma):
    """Create a 2D Gaussian kernel with the given sigma."""
    ksize = int(6 * sigma + 1)
    if ksize % 2 == 0:
        ksize += 1
    ax = np.linspace(-(ksize // 2), (ksize // 2), ksize)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= np.sum(kernel)
    return kernel


def build_gaussian_pyramid(img, num_octaves=2, num_scales=3, sigma_init=1.6):
    """Multi-octave Gaussian pyramid: each octave is downsampled by 0.5 and
    has (num_scales + 3) blurred levels (3 extra levels to build DoG)."""
    pyramid = []
    k = 2 ** (1.0 / num_scales)

    current_image = img.copy()
    for o in range(num_octaves):
        octave_images = []
        sigmas = [sigma_init * (k**i) for i in range(num_scales + 3)]

        for s in sigmas:
            effective_sigma = s * (2**o)
            kernel = gaussian_filter(effective_sigma)
            blurred = cv2.filter2D(current_image, -1, kernel)
            octave_images.append(blurred)

        pyramid.append(octave_images)
        current_image = cv2.resize(current_image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)

    return pyramid


def build_DoG_pyramid(gauss_pyramid, num_scales=3):
    """Difference-of-Gaussians pyramid for each octave."""
    DoG_pyramid = []
    for octave_images in gauss_pyramid:
        DoG_octave = [octave_images[i + 1] - octave_images[i] for i in range(len(octave_images) - 1)]
        DoG_pyramid.append(DoG_octave)
    return DoG_pyramid


def find_keypoints(DoG_pyramid, num_scales=3, contrast_thresh=0.04, edge_thresh=10):
    """Detect scale-space extrema in the DoG pyramid, rejecting low-contrast
    and edge-like (Hessian-based) points."""
    keypoints = []
    for o_idx, DoG_octave in enumerate(DoG_pyramid):
        for s_idx in range(1, len(DoG_octave) - 1):
            dog_prev, dog_curr, dog_next = DoG_octave[s_idx - 1], DoG_octave[s_idx], DoG_octave[s_idx + 1]
            h, w = dog_curr.shape

            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    val = dog_curr[y, x]
                    if abs(val) < contrast_thresh:
                        continue

                    patch_prev = dog_prev[y - 1:y + 2, x - 1:x + 2]
                    patch_curr = dog_curr[y - 1:y + 2, x - 1:x + 2]
                    patch_next = dog_next[y - 1:y + 2, x - 1:x + 2]
                    neighbors = np.concatenate((patch_prev.flatten(), patch_curr.flatten(), patch_next.flatten()))
                    neighbors = np.delete(neighbors, len(neighbors) // 2)

                    if (val > np.max(neighbors)) or (val < np.min(neighbors)):
                        dx = (dog_curr[y, x + 1] - dog_curr[y, x - 1]) / 2.0
                        dy = (dog_curr[y + 1, x] - dog_curr[y - 1, x]) / 2.0
                        dxx = dog_curr[y, x + 1] - 2.0 * dog_curr[y, x] + dog_curr[y, x - 1]
                        dyy = dog_curr[y + 1, x] - 2.0 * dog_curr[y, x] + dog_curr[y - 1, x]
                        dxy = ((dog_curr[y + 1, x + 1] - dog_curr[y + 1, x - 1]) -
                               (dog_curr[y - 1, x + 1] - dog_curr[y - 1, x - 1])) / 4.0
                        det = dxx * dyy - (dxy**2)
                        trace = dxx + dyy
                        if det > 0 and (trace**2 / det) < (edge_thresh + 1) ** 2:
                            keypoints.append((x, y, o_idx, s_idx))

    return keypoints


def assign_orientations(gauss_pyramid, keypoints, num_scales=3):
    """Assign one or two principal orientations per keypoint via a 36-bin
    gradient-magnitude-weighted orientation histogram."""
    oriented_keypoints = []
    radius, num_bins = 8, 36
    for (x, y, o_idx, s_idx) in keypoints:
        img_blur = gauss_pyramid[o_idx][s_idx + 1]
        h, w = img_blur.shape

        if x < radius or x >= (w - radius) or y < radius or y >= (h - radius):
            continue

        region = img_blur[y - radius:y + radius + 1, x - radius:x + radius + 1]
        gx = cv2.Sobel(region, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(region, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        ori = np.arctan2(gy, gx)

        hist, bin_edges = np.histogram(ori, bins=num_bins, range=(-np.pi, np.pi), weights=mag)
        main_idx = np.argmax(hist)
        main_angle = bin_edges[main_idx]
        oriented_keypoints.append((x, y, o_idx, s_idx, main_angle))

        peak_val = hist[main_idx]
        hist[main_idx] = 0
        second_idx = np.argmax(hist)
        if hist[second_idx] > 0.8 * peak_val:
            oriented_keypoints.append((x, y, o_idx, s_idx, bin_edges[second_idx]))

    return oriented_keypoints


def compute_descriptors(gauss_pyramid, oriented_keypoints, num_scales=3):
    """128-D SIFT descriptor: 4x4 grid of 8-bin orientation histograms
    over a 16x16 window, rotated to the keypoint orientation, then
    normalize-clip-renormalize."""
    descriptors = []
    window_size, cell_size, num_bins, alpha_clip = 16, 4, 8, 0.2

    for (x, y, o_idx, s_idx, angle) in oriented_keypoints:
        img_blur = gauss_pyramid[o_idx][s_idx + 1]
        h, w = img_blur.shape
        half_win = window_size // 2

        if x < half_win or x >= (w - half_win) or y < half_win or y >= (h - half_win):
            continue

        region = img_blur[y - half_win:y + half_win, x - half_win:x + half_win]
        gx = cv2.Sobel(region, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(region, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        ori = np.arctan2(gy, gx)

        ori = ori - angle
        ori = (ori + np.pi) % (2.0 * np.pi) - np.pi

        descriptor = []
        for i in range(0, window_size, cell_size):
            for j in range(0, window_size, cell_size):
                cell_mag = mag[i:i + cell_size, j:j + cell_size]
                cell_ori = ori[i:i + cell_size, j:j + cell_size]
                hist_cell, _ = np.histogram(cell_ori, bins=num_bins, range=(-np.pi, np.pi), weights=cell_mag)
                descriptor.extend(hist_cell.tolist())

        descriptor = np.array(descriptor, dtype=np.float32)
        norm_desc = np.linalg.norm(descriptor)
        if norm_desc > 1e-7:
            descriptor /= norm_desc
        descriptor = np.clip(descriptor, 0, alpha_clip)
        norm_desc = np.linalg.norm(descriptor)
        if norm_desc > 1e-7:
            descriptor /= norm_desc

        descriptors.append(((x, y, o_idx, s_idx, angle), descriptor))
    return descriptors


def match_features(descs1, descs2, ratio=0.75):
    """Nearest-neighbor matching with Lowe's ratio test."""
    matches = []
    for i, (kp1, d1) in enumerate(descs1):
        best_distance, second_best, best_j = float("inf"), float("inf"), -1
        for j, (kp2, d2) in enumerate(descs2):
            dist = np.linalg.norm(d1 - d2)
            if dist < best_distance:
                second_best, best_distance, best_j = best_distance, dist, j
            elif dist < second_best:
                second_best = dist

        if best_distance < ratio * second_best:
            matches.append((i, best_j, best_distance))
    return matches


def run_sift(image_path1, image_path2, num_octaves=2, num_scales=3,
             contrast_thresh=0.04, edge_thresh=10, ratio=0.75, top_n=500):
    """Run the full SIFT pipeline on a pair of images: detect, describe, and match.

    Args:
        image_path1, image_path2: Paths to the two images to match.
        num_octaves: Number of Gaussian-pyramid octaves (each halves
            the image resolution from the previous one).
        num_scales: Number of scales per octave; each octave uses
            num_scales+3 Gaussian levels to produce num_scales+2 DoG
            levels, of which the interior num_scales are searched for
            extrema.
        contrast_thresh: Minimum |DoG value| for a candidate keypoint
            to be considered (low-contrast rejection).
        edge_thresh: Hessian-ratio threshold for edge-response
            rejection (higher = more permissive of edge-like points).
        ratio: Lowe's ratio-test threshold for accepting a match
            (best match must be closer than ``ratio`` times the
            second-best match).
        top_n: Maximum number of matches to keep, ranked by ascending
            descriptor distance (strongest matches first).

    Returns:
        A 5-tuple ``(img1_original, img2_original, descs1, descs2,
        top_matches)``: the two grayscale source images, each image's
        list of (keypoint, descriptor) pairs, and the accepted matches
        as ``(index_into_descs1, index_into_descs2, distance)``.

    Raises:
        FileNotFoundError: If either image fails to load.
    """
    img1_original = cv2.imread(str(image_path1), cv2.IMREAD_GRAYSCALE)
    img2_original = cv2.imread(str(image_path2), cv2.IMREAD_GRAYSCALE)
    if img1_original is None or img2_original is None:
        raise FileNotFoundError(
            f"Could not load '{image_path1}' and/or '{image_path2}'. "
            "See Data/README.md for how to obtain a test image pair, or "
            "pass --image1/--image2 explicitly."
        )

    imgf1 = np.float32(img1_original) / 255.0
    imgf2 = np.float32(img2_original) / 255.0

    pyr1 = build_gaussian_pyramid(imgf1, num_octaves, num_scales, sigma_init=1.6)
    pyr2 = build_gaussian_pyramid(imgf2, num_octaves, num_scales, sigma_init=1.6)

    dog_pyr1 = build_DoG_pyramid(pyr1, num_scales)
    dog_pyr2 = build_DoG_pyramid(pyr2, num_scales)

    keypoints1 = find_keypoints(dog_pyr1, num_scales, contrast_thresh, edge_thresh)
    keypoints2 = find_keypoints(dog_pyr2, num_scales, contrast_thresh, edge_thresh)

    oriented_kps1 = assign_orientations(pyr1, keypoints1, num_scales)
    oriented_kps2 = assign_orientations(pyr2, keypoints2, num_scales)

    descs1 = compute_descriptors(pyr1, oriented_kps1, num_scales)
    descs2 = compute_descriptors(pyr2, oriented_kps2, num_scales)

    raw_matches = sorted(match_features(descs1, descs2, ratio=ratio), key=lambda m: m[2])
    top_matches = raw_matches[:top_n]

    return img1_original, img2_original, descs1, descs2, top_matches


def draw_matches(img1_original, img2_original, descs1, descs2, matches, seed=42):
    """Compose a side-by-side visualization with matched keypoints joined by colored lines.

    Args:
        img1_original, img2_original: The two grayscale source images.
        descs1, descs2: Per-image (keypoint, descriptor) lists, as
            returned by :func:`run_sift`.
        matches: Accepted matches, as returned by :func:`run_sift`.
        seed: RNG seed for per-match line/marker colors, so the
            visualization is reproducible across runs.

    Returns:
        A single BGR image with both source images placed side by
        side and each match drawn as a colored connecting line.
    """
    img1_color = cv2.cvtColor(img1_original, cv2.COLOR_GRAY2BGR)
    img2_color = cv2.cvtColor(img2_original, cv2.COLOR_GRAY2BGR)
    h1, w1 = img1_color.shape[:2]
    h2, w2 = img2_color.shape[:2]
    combined = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    combined[:h1, :w1] = img1_color
    combined[:h2, w1:w1 + w2] = img2_color

    rng = np.random.default_rng(seed=seed)
    for (i, j, _dist) in matches:
        (x1, y1, *_), _ = descs1[i]
        (x2, y2, *_), _ = descs2[j]
        pt1, pt2 = (int(x1), int(y1)), (int(x2 + w1), int(y2))
        color = tuple(int(c) for c in rng.integers(0, 256, size=3))
        cv2.circle(combined, pt1, 4, color, -1)
        cv2.circle(combined, pt2, 4, color, -1)
        cv2.line(combined, pt1, pt2, color, 1)

    return combined


def main():
    """Parse CLI arguments, run SIFT on the given (or default) image pair, and display the matches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image1", default=str(data_path("Eiffel3.jpg")))
    parser.add_argument("--image2", default=str(data_path("Eiffel4.jpg")))
    args = parser.parse_args()

    img1_original, img2_original, descs1, descs2, matches = run_sift(args.image1, args.image2)
    combined = draw_matches(img1_original, img2_original, descs1, descs2, matches)

    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
    plt.title("Custom SIFT Feature Matches")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
