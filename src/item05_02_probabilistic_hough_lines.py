"""Item 5: Probabilistic Hough transform for straight-line-segment detection.

A manual implementation of the probabilistic Hough transform (voting,
then walking connected runs of edge points along each detected line to
emit segments). The original version of this script built the manual
function but then called cv2.HoughLinesP instead of it; this version
actually runs the manual implementation.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

from common.paths import data_path


def probabilistic_hough_transform(edges, rho_resolution=1, theta_resolution=np.deg2rad(1),
                                   vote_threshold=50, min_segment_length=50, max_gap=10):
    """Manual probabilistic Hough transform.

    Args:
        edges: Binary edge image (e.g. Canny output).
        rho_resolution: Precision of rho, in pixels.
        theta_resolution: Angle precision, in radians.
        vote_threshold: Minimum votes for a (rho, theta) cell to be considered a line.
        min_segment_length: Minimum length of a segment to keep.
        max_gap: Maximum allowed gap between consecutive points on the line.

    Returns:
        List of segments as (x1, y1, x2, y2).
    """
    height, width = edges.shape
    diagonal_length = int(np.ceil(np.sqrt(height**2 + width**2)))
    rhos = np.arange(-diagonal_length, diagonal_length + 1, rho_resolution)
    thetas = np.arange(0, np.pi, theta_resolution)

    accumulator = np.zeros((len(rhos), len(thetas)), dtype=np.int32)
    y_indices, x_indices = np.nonzero(edges)

    cos_values = np.cos(thetas)
    sin_values = np.sin(thetas)

    for i in range(len(x_indices)):
        x, y = x_indices[i], y_indices[i]
        for j in range(len(thetas)):
            rho_val = int(round(x * cos_values[j] + y * sin_values[j])) + diagonal_length
            accumulator[rho_val, j] += 1

    detected_segments = []
    for i in range(accumulator.shape[0]):
        for j in range(accumulator.shape[1]):
            if accumulator[i, j] < vote_threshold:
                continue

            rho_val, theta_val = rhos[i], thetas[j]

            tolerance = 2.0
            distances = np.abs(x_indices * np.cos(theta_val) + y_indices * np.sin(theta_val) - rho_val)
            indices = np.where(distances < tolerance)[0]
            if len(indices) == 0:
                continue

            x_line, y_line = x_indices[indices], y_indices[indices]
            projections = x_line * np.cos(theta_val) + y_line * np.sin(theta_val)
            sorted_indices = np.argsort(projections)
            x_line_sorted, y_line_sorted = x_line[sorted_indices], y_line[sorted_indices]
            projections_sorted = projections[sorted_indices]

            segment_start = 0
            for k in range(1, len(projections_sorted)):
                if projections_sorted[k] - projections_sorted[k - 1] > max_gap:
                    if projections_sorted[k - 1] - projections_sorted[segment_start] >= min_segment_length:
                        detected_segments.append((
                            x_line_sorted[segment_start], y_line_sorted[segment_start],
                            x_line_sorted[k - 1], y_line_sorted[k - 1],
                        ))
                    segment_start = k

            if projections_sorted[-1] - projections_sorted[segment_start] >= min_segment_length:
                detected_segments.append((
                    x_line_sorted[segment_start], y_line_sorted[segment_start],
                    x_line_sorted[-1], y_line_sorted[-1],
                ))

    return detected_segments


def main(scale_factor=0.1):
    """Detect and draw probabilistic-Hough line segments in the SPOT image.

    The manual accumulator loop below is O(edge_pixels * num_angles) in
    pure Python. Imag_03_Spot.jpg is 6000x6000 with ~4M Canny edge pixels,
    which makes that loop impractically slow at full resolution (hours).
    Downscaling first (same trick item05_01_hough_lines.py uses for the
    standard Hough transform) keeps this runnable in reasonable time while
    still exercising the manual implementation end to end.

    Args:
        scale_factor: Fraction the source image is resized by before
            edge detection. Measured timings: 0.25 -> exceeded 180s,
            0.1 (the default) -> ~30s. Increase for more spatial
            detail at the cost of runtime.
    """
    image = cv2.imread(str(data_path("Imag_03_Spot.jpg")), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("Error: Unable to load image.")
        return

    small_image = cv2.resize(image, None, fx=scale_factor, fy=scale_factor)
    edges = cv2.Canny(small_image, 50, 150, apertureSize=3)
    detected_segments = probabilistic_hough_transform(
        edges, vote_threshold=50, min_segment_length=50, max_gap=10)

    color_image = cv2.cvtColor(small_image, cv2.COLOR_GRAY2BGR)
    for x1, y1, x2, y2 in detected_segments:
        cv2.line(color_image, (x1, y1), (x2, y2), (0, 0, 255), 3, cv2.LINE_AA)

    plt.imshow(cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB))
    plt.title(f"Probabilistic Hough: {len(detected_segments)} segments (image scaled x{scale_factor})")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
