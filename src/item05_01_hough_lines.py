"""Item 5: Hough transform for straight-line detection in the SPOT image.

Edges come from cv2.Canny (edge detection isn't the target of this
item), but the Hough accumulator, voting, and line extraction are
implemented manually rather than via cv2.HoughLines.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

from common.paths import data_path


def detect_edges(image, scale_factor=0.5, low_threshold=50, high_threshold=200):
    small_image = cv2.resize(image, None, fx=scale_factor, fy=scale_factor)
    grayscale_image = cv2.cvtColor(small_image, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(grayscale_image, low_threshold, high_threshold)


def hough_transform(edges_detected, angle_resolution=1):
    """Manual Hough accumulator: votes for (rho, theta) line parameters."""
    height, width = edges_detected.shape
    diagonal_length = int(np.ceil(np.sqrt(height**2 + width**2)))

    angle_range = np.deg2rad(np.arange(0, 180, angle_resolution))
    num_angles = len(angle_range)
    hough_accumulator = np.zeros((2 * diagonal_length, num_angles), dtype=np.int32)

    cos_values = np.cos(angle_range)
    sin_values = np.sin(angle_range)
    y_coords, x_coords = np.nonzero(edges_detected)

    for angle_index in range(num_angles):
        r_values = np.round(x_coords * cos_values[angle_index] + y_coords * sin_values[angle_index]).astype(np.int32)
        r_indices = r_values + diagonal_length
        np.add.at(hough_accumulator[:, angle_index], r_indices, 1)

    return hough_accumulator, angle_range, diagonal_length


def extract_lines(hough_accumulator, angle_range, diagonal_length, vote_threshold=500):
    detected_lines = []
    for r_idx in range(hough_accumulator.shape[0]):
        for theta_idx in range(hough_accumulator.shape[1]):
            votes = hough_accumulator[r_idx, theta_idx]
            if votes >= vote_threshold:
                r = r_idx - diagonal_length
                theta = angle_range[theta_idx]
                detected_lines.append((r, theta, votes))

    return sorted(detected_lines, key=lambda line: line[2], reverse=True)


def draw_lines(image, detected_lines, scale_factor):
    output_image = image.copy()
    for r_small, theta, _votes in detected_lines:
        r_original = r_small / scale_factor
        cos_theta, sin_theta = np.cos(theta), np.sin(theta)
        x0, y0 = cos_theta * r_original, sin_theta * r_original

        x1, y1 = int(x0 + 1000 * (-sin_theta)), int(y0 + 1000 * cos_theta)
        x2, y2 = int(x0 - 1000 * (-sin_theta)), int(y0 - 1000 * cos_theta)
        cv2.line(output_image, (x1, y1), (x2, y2), (0, 0, 255), 2)

    return output_image


def main():
    scale_factor = 0.5
    original_image = cv2.imread(str(data_path("Imag_03_Spot.jpg")))

    edges_detected = detect_edges(original_image, scale_factor=scale_factor)
    hough_accumulator, angle_range, diagonal_length = hough_transform(edges_detected)
    detected_lines = extract_lines(hough_accumulator, angle_range, diagonal_length, vote_threshold=500)
    output_image = draw_lines(original_image, detected_lines, scale_factor)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(edges_detected, cmap="gray")
    plt.title("Edge Detection Result")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB))
    plt.title("Detected Lines on Original Image")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
