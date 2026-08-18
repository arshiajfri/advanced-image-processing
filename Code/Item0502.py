import cv2
import numpy as np
import matplotlib.pyplot as plt

def probabilistic_hough_transform(edges, rho_resolution=1, theta_resolution=np.deg2rad(1),
                                  vote_threshold=50, min_segment_length=50, max_gap=10):
    """
    Manual implementation of the Probabilistic Hough Transform.
    
    Parameters:
      edges: Binary edge image (e.g., Canny output)
      rho_resolution: Precision of rho (in pixels)
      theta_resolution: Angle precision (in radians)
      vote_threshold: Minimum votes required to consider a cell in the accumulator
      min_segment_length: Minimum length of a line segment to be considered
      max_gap: Maximum allowed gap between consecutive points on the line
    
    Returns:
      List of detected lines in the format (x1, y1, x2, y2)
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
        x = x_indices[i]
        y = y_indices[i]
        for j in range(len(thetas)):
            rho_val = int(round(x * cos_values[j] + y * sin_values[j])) + diagonal_length
            accumulator[rho_val, j] += 1

    detected_segments = []
    for i in range(accumulator.shape[0]):
        for j in range(accumulator.shape[1]):
            if accumulator[i, j] >= vote_threshold:
                rho_val = rhos[i]
                theta_val = thetas[j]
                
                tolerance = 2.0  # Allowed deviation (pixels)
                distances = np.abs(x_indices * np.cos(theta_val) + y_indices * np.sin(theta_val) - rho_val)
                indices = np.where(distances < tolerance)[0]
                if len(indices) == 0:
                    continue
                
                x_line = x_indices[indices]
                y_line = y_indices[indices]
                projections = x_line * np.cos(theta_val) + y_line * np.sin(theta_val)
                sorted_indices = np.argsort(projections)
                x_line_sorted = x_line[sorted_indices]
                y_line_sorted = y_line[sorted_indices]
                projections_sorted = projections[sorted_indices]
                
                segment_start = 0
                for k in range(1, len(projections_sorted)):
                    if projections_sorted[k] - projections_sorted[k - 1] > max_gap:
                        if projections_sorted[k - 1] - projections_sorted[segment_start] >= min_segment_length:
                            x1, y1 = x_line_sorted[segment_start], y_line_sorted[segment_start]
                            x2, y2 = x_line_sorted[k - 1], y_line_sorted[k - 1]
                            detected_segments.append((x1, y1, x2, y2))
                        segment_start = k
                
                if projections_sorted[-1] - projections_sorted[segment_start] >= min_segment_length:
                    x1, y1 = x_line_sorted[segment_start], y_line_sorted[segment_start]
                    x2, y2 = x_line_sorted[-1], y_line_sorted[-1]
                    detected_segments.append((x1, y1, x2, y2))
    
    return detected_segments

def main():
    """Main function to execute edge detection and probabilistic Hough transform."""
    image = cv2.imread('V2/Data/Imag_03_Spot.jpg', cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("Error: Unable to load image.")
        return
    
    edges = cv2.Canny(image, 50, 150, apertureSize=3)
    # detected_lines = probabilistic_hough_transform(edges, vote_threshold=50, min_segment_length=50, max_gap=10)
    detected_lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, None, 50, 10)
    
    color_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if detected_lines is not None:
        for i in range(0, len(detected_lines)):
            l = detected_lines[i][0]
            cv2.line(color_image, (l[0], l[1]), (l[2], l[3]), (0,0,255), 3, cv2.LINE_AA)
    
    plt.imshow(color_image)
    plt.title('Detected Line')
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    main()
