"""Item 4: Geometric correction of the SPOT image (2D models).

Fits 2D Conformal, Affine, Polynomial (degree 2 and 3), and Projective
transforms from image (x, y) to ground (X, Y) coordinates using the
control points in Image_03_Spot_Coordinates.txt. 67% of the points are
used to build each model (GCPs) and the remaining 33% are held out as
Independent Check Points (ICPs) to report each model's RMSE accuracy,
per the assignment spec. The fitted degree-2 polynomial is then used
to resample the image onto a regular ground grid, both with nearest
neighbor and with bilinear interpolation.
"""

from itertools import combinations

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common.paths import data_path
from common.gcp import split_control_points


# ---------------------------------------------------------------- I/O ----

def load_spot_image():
    return cv2.imread(str(data_path("Imag_03_Spot.jpg")))


def load_control_points():
    points = pd.read_csv(
        data_path("Image_03_Spot_Coordinates.txt"),
        header=None,
        sep=r"\s+",
        names=["No", "x", "y", "X", "Y", "Z"],
    )
    return points.sort_values("No").reset_index(drop=True)


# ------------------------------------------------------------- Plots ----

def show_image(image_data, title="Spot Image"):
    plt.imshow(image_data, cmap="gray")
    colorbar = plt.colorbar(orientation="vertical")
    colorbar.set_label("Pixel Intensity", fontsize=14, weight="bold")
    plt.title(title, fontsize=15, color="black", weight="bold")
    plt.axis("off")
    plt.show()


def plot_histogram(image_data):
    plt.hist(image_data.ravel(), bins=256, range=[0, 256], color="purple", edgecolor="black", alpha=0.7)
    plt.title("Grayscale Image Histogram", fontsize=16, fontweight="bold", color="black")
    plt.xlabel("Pixel Intensity", fontsize=14, color="darkslategray")
    plt.ylabel("Frequency", fontsize=14, color="darkslategray")
    plt.grid()
    plt.show()


def _annotate_points(points):
    for i in range(points.shape[0]):
        x_coord, y_coord = points.iloc[i, 1], points.iloc[i, 2]
        plt.text(x_coord + 80, y_coord - 10, str(points.iloc[i, 0]), fontsize=12, color="red", weight="bold",
                  bbox=dict(facecolor="white", edgecolor="red", boxstyle="round,pad=0.3", alpha=0.5))


def plot_points(image_data, points, title="Spot Image with Ground Control Points (GCPs)"):
    plt.imshow(image_data, cmap="gray")
    colorbar = plt.colorbar(orientation="vertical")
    colorbar.set_label("Pixel Intensity", fontsize=14, weight="bold")
    plt.scatter(points.iloc[:, 1], points.iloc[:, 2], c="yellow", marker="X", s=150,
                label="Points", edgecolor="black", linewidths=2)
    _annotate_points(points)
    plt.title(title, fontsize=15, color="black", weight="bold")
    plt.legend(loc="upper right", fontsize=12)
    plt.axis("off")
    plt.show()


def plot_gcp_icp(image_data, icp_points, gcp_points, points,
                  title="Spot Image with GCPs and Independent Check Points (ICPs)"):
    plt.imshow(image_data, cmap="gray")
    colorbar = plt.colorbar(orientation="vertical")
    colorbar.set_label("Pixel Intensity", fontsize=14, weight="bold")
    plt.scatter(icp_points.iloc[:, 1], icp_points.iloc[:, 2], c="green", marker="X", s=150,
                label="ICP", edgecolor="black", linewidths=2)
    plt.scatter(gcp_points.iloc[:, 1], gcp_points.iloc[:, 2], c="yellow", marker="o", s=150,
                label="GCP", edgecolor="black", linewidths=2)
    _annotate_points(points)
    plt.title(title, fontsize=15, color="black", weight="bold")
    plt.legend(loc="upper right", fontsize=12)
    plt.axis("off")
    plt.show()


def plot_dr_vectors(img, icp_points, gcp_points, points, dr_x, dr_y, scale_factor=1):
    plt.imshow(img, cmap="gray")
    colorbar = plt.colorbar(orientation="vertical")
    colorbar.set_label("Pixel Intensity", fontsize=14, weight="bold")
    plt.scatter(icp_points.iloc[:, 1], icp_points.iloc[:, 2], c="green", marker="X", s=150,
                label="ICP", edgecolor="black", linewidths=2)
    plt.scatter(gcp_points.iloc[:, 1], gcp_points.iloc[:, 2], c="yellow", marker="o", s=150,
                label="GCP", edgecolor="black", linewidths=2)
    _annotate_points(points)
    plt.title("Spot Image with GCPs, ICPs, and Residual Vectors (Calculated - Actual ICP)",
               fontsize=15, color="black", weight="bold")
    plt.legend(loc="upper right", fontsize=12)
    plt.quiver(icp_points.iloc[:, 1], icp_points.iloc[:, 2], dr_x * scale_factor, dr_y * scale_factor,
               angles="xy", scale_units="xy", scale=1, color="r")
    plt.xlabel("X (ICP)")
    plt.ylabel("Y (ICP)")
    plt.grid()
    plt.axis("off")
    plt.show()


# ------------------------------------------------------------ Accuracy ----

def calculate_RMSE(observed_x, observed_y, calculated_x, calculated_y):
    dr_x = calculated_x - observed_x
    dr_y = calculated_y - observed_y
    residuals = np.sqrt(dr_x**2 + dr_y**2)
    rmse = np.sqrt(np.sum(residuals**2) / (len(residuals) - 1))
    return rmse, dr_x, dr_y


# --------------------------------------------------------- 2D models ----
# Each model is fit from n GCPs (x_GCP, y_GCP <-> X_GCP, Y_GCP) via
# least squares, then evaluated at arbitrary (X_coord, Y_coord).

def conformal(x_GCP, y_GCP, X_GCP, Y_GCP, X_coord, Y_coord):
    n = x_GCP.shape[0]
    L = np.concatenate((x_GCP, y_GCP))

    A = np.zeros((2 * n, 4))
    for i in range(2 * n):
        if i < n:
            A[i, :] = [X_GCP[i], Y_GCP[i], 1, 0]
        else:
            j = i - n
            A[i, :] = [Y_GCP[j], -X_GCP[j], 0, 1]

    N = np.dot(A.T, A)
    S = np.dot(A.T, L)
    X = np.dot(np.linalg.inv(N), S)
    a, b, c, d = X

    x_coord_calc = a * X_coord + b * Y_coord + c
    y_coord_calc = -b * X_coord + a * Y_coord + d
    return x_coord_calc, y_coord_calc


def affine(x_GCP, y_GCP, X_GCP, Y_GCP, X_coord, Y_coord):
    n = x_GCP.shape[0]
    L = np.concatenate((x_GCP, y_GCP))

    A = np.zeros((2 * n, 6))
    for i in range(2 * n):
        if i < n:
            A[i, :] = [X_GCP[i], Y_GCP[i], 1, 0, 0, 0]
        else:
            j = i - n
            A[i, :] = [0, 0, 0, X_GCP[j], Y_GCP[j], 1]

    X = np.dot(np.linalg.inv(np.dot(A.T, A)), np.dot(A.T, L))
    a1, a2, a3, b1, b2, b3 = X

    x_coord_calc = a1 * X_coord + a2 * Y_coord + a3
    y_coord_calc = b1 * X_coord + b2 * Y_coord + b3
    return x_coord_calc, y_coord_calc


def affine_backward(x_GCP, y_GCP, X_GCP, Y_GCP, X_coord, Y_coord):
    """Fits image (x, y) as a function of ground (X, Y) -- the inverse direction of affine()."""
    n = x_GCP.shape[0]
    L = np.concatenate((X_GCP, Y_GCP))

    A = np.zeros((2 * n, 6))
    for i in range(2 * n):
        if i < n:
            A[i, :] = [x_GCP[i], y_GCP[i], 1, 0, 0, 0]
        else:
            j = i - n
            A[i, :] = [0, 0, 0, x_GCP[j], y_GCP[j], 1]

    X = np.dot(np.linalg.inv(np.dot(A.T, A)), np.dot(A.T, L))
    a1, a2, a3, b1, b2, b3 = X

    x_coord_calc = a1 * X_coord + a2 * Y_coord + a3
    y_coord_calc = b1 * X_coord + b2 * Y_coord + b3
    return x_coord_calc, y_coord_calc


def polynomialD2(x_GCP, y_GCP, X_GCP, Y_GCP, X_coord, Y_coord):
    n = x_GCP.shape[0]
    L = np.concatenate((x_GCP, y_GCP))

    A = np.zeros((2 * n, 12))
    for i in range(2 * n):
        if i < n:
            A[i, :] = [1, Y_GCP[i], X_GCP[i], Y_GCP[i]**2, X_GCP[i] * Y_GCP[i], X_GCP[i]**2,
                       0, 0, 0, 0, 0, 0]
        else:
            j = i - n
            A[i, :] = [0, 0, 0, 0, 0, 0,
                       1, Y_GCP[j], X_GCP[j], Y_GCP[j]**2, X_GCP[j] * Y_GCP[j], X_GCP[j]**2]

    N = np.dot(A.T, A)
    S = np.dot(A.T, L)
    X = np.dot(np.linalg.inv(N), S)
    a00, a01, a10, a02, a11, a20, b00, b01, b10, b02, b11, b20 = X

    x_coord_calc = a00 + a01 * Y_coord + a10 * X_coord + a02 * (Y_coord**2) + a11 * X_coord * Y_coord + a20 * (X_coord**2)
    y_coord_calc = b00 + b01 * Y_coord + b10 * X_coord + b02 * (Y_coord**2) + b11 * X_coord * Y_coord + b20 * (X_coord**2)
    return x_coord_calc, y_coord_calc


def polynomialD3(x_GCP, y_GCP, X_GCP, Y_GCP, X_coord, Y_coord):
    """3rd-degree polynomial, fit over every combination of the higher-order terms.

    Kept exactly as originally written: this enumerates all subsets of
    the four cubic terms (1 to 4 of them) on top of the fixed
    degree-<=2 terms, returning one (x_calc, y_calc) pair per subset
    rather than a single "the" cubic fit -- that combinatorial search
    is the original author's design and is left untouched here.
    """
    n = x_GCP.shape[0]
    L = np.concatenate((x_GCP, y_GCP))

    A = np.zeros((n * 2, 20))
    for i in range(n * 2):
        if i < n:
            A[i, :] = [
                1, Y_GCP[i], X_GCP[i], Y_GCP[i]**2, X_GCP[i] * Y_GCP[i], X_GCP[i]**2,
                Y_GCP[i]**3, (X_GCP[i]**2) * Y_GCP[i], X_GCP[i] * (Y_GCP[i]**2), X_GCP[i]**3,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            ]
        else:
            j = i - n
            A[i, :] = [
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                1, Y_GCP[j], X_GCP[j], Y_GCP[j]**2, X_GCP[j] * Y_GCP[j], X_GCP[j]**2,
                Y_GCP[j]**3, (X_GCP[j]**2) * Y_GCP[j], X_GCP[j] * (Y_GCP[j]**2), X_GCP[j]**3
            ]

    coord_terms = []
    for j in range(X_coord.shape[0]):
        coord_terms.append([
            1, Y_coord[j], X_coord[j], Y_coord[j]**2, X_coord[j] * Y_coord[j], X_coord[j]**2,
            Y_coord[j]**3, (X_coord[j]**2) * Y_coord[j], X_coord[j] * (Y_coord[j]**2), X_coord[j]**3
        ])
    coord_terms = np.array(coord_terms)

    base_terms = [(0, 10), (1, 11), (2, 12), (3, 13), (4, 14), (5, 15)]
    additional_terms = [(6, 16), (7, 17), (8, 18), (9, 19)]

    x_coord_calc, y_coord_calc = [], []
    for i in range(4):
        for pairs in combinations(additional_terms, i + 1):
            selected_pairs = base_terms.copy()
            selected_pairs += pairs

            selected_indices = [index for pair in selected_pairs for index in pair]
            selected_indices.sort()

            Anew = A[:, selected_indices]
            Anew = Anew.astype(np.longdouble)
            L = L.astype(np.longdouble)

            N = np.dot(Anew.T, Anew)
            S = np.dot(Anew.T, L)
            N = N.astype(np.float64)
            S = S.astype(np.float64)

            X = np.dot(np.linalg.inv(N), S)

            filtered_selected_indices = [item for item in selected_indices if item < 10]
            filtered_ICP_points = np.tile(coord_terms[:, filtered_selected_indices], (1, 2))

            xy_calc = filtered_ICP_points * X

            x_coord_calc.append(np.sum(xy_calc[:, :int(X.shape[0] / 2)], axis=1))
            y_coord_calc.append(np.sum(xy_calc[:, int(X.shape[0] / 2):], axis=1))

    return x_coord_calc, y_coord_calc


def projective(x_GCP, y_GCP, X_GCP, Y_GCP, X_coord, Y_coord):
    n = x_GCP.shape[0]
    L = np.concatenate((x_GCP, y_GCP))

    A = np.zeros((2 * n, 8))
    for i in range(2 * n):
        if i < n:
            A[i, :] = [X_GCP[i], Y_GCP[i], 1, 0, 0, 0, -x_GCP[i] * X_GCP[i], -x_GCP[i] * Y_GCP[i]]
        else:
            j = i - n
            A[i, :] = [0, 0, 0, X_GCP[j], Y_GCP[j], 1, -y_GCP[j] * X_GCP[j], -y_GCP[j] * Y_GCP[j]]

    X = np.dot(np.linalg.inv(np.dot(A.T, A)), np.dot(A.T, L))
    a1, a2, a3, b1, b2, b3, c1, c2 = X

    x_coord_calc = (a1 * X_coord + a2 * Y_coord + a3) / (c1 * X_coord + c2 * Y_coord + 1)
    y_coord_calc = (b1 * X_coord + b2 * Y_coord + b3) / (c1 * X_coord + c2 * Y_coord + 1)
    return x_coord_calc, y_coord_calc


# ------------------------------------------------------- Resampling ----

def bilinear_interpolation_vectorized(image_data, x_img, y_img):
    """Bilinear resampling of a single-channel-indexed image at fractional (x, y) coordinates."""
    image_data = np.vstack([image_data, image_data[-1:, :]])
    image_data = np.hstack([image_data, image_data[:, -1:]])

    x_int = np.floor(x_img).astype(int)
    y_int = np.floor(y_img).astype(int)
    x_frac = x_img - x_int
    y_frac = y_img - y_int

    L00 = image_data[x_int, y_int, 0]
    L10 = image_data[x_int + 1, y_int, 0]
    L01 = image_data[x_int, y_int + 1, 0]
    L11 = image_data[x_int + 1, y_int + 1, 0]

    DN = (L00 * (1 - x_frac) * (1 - y_frac) +
          L10 * x_frac * (1 - y_frac) +
          L01 * (1 - x_frac) * y_frac +
          L11 * x_frac * y_frac)
    return np.round(DN).astype(int)


def resample_to_ground_grid(image_data, x_GCP, y_GCP, X_GCP, Y_GCP):
    """Backward-map a regular ground grid into image space and resample it
    both with nearest-neighbor and bilinear interpolation (assignment's
    required radiometric resampling method)."""
    x_corners = np.array([0, 0, image_data.shape[0], image_data.shape[0]])
    y_corners = np.array([0, image_data.shape[1], image_data.shape[1], 0])
    X_corners, Y_corners = affine_backward(x_GCP, y_GCP, X_GCP, Y_GCP, x_corners, y_corners)
    X_corners, Y_corners = np.round(X_corners), np.round(Y_corners)

    X_indices = np.arange(X_corners.min() - 10, X_corners.max() + 10, 10)
    Y_indices = np.arange(Y_corners.min() - 10, Y_corners.max() + 10, 10)

    plt.plot(np.append(X_corners, X_corners[0]), np.append(Y_corners, Y_corners[0]), "b-")
    plt.scatter(X_corners, Y_corners, color="red")
    plt.plot([X_indices.min(), X_indices.min(), X_indices.max(), X_indices.max(), X_indices.min()],
             [Y_indices.min(), Y_indices.max(), Y_indices.max(), Y_indices.min(), Y_indices.min()], "b-")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Rectangle from Corner Points with 10-Meter Grid")
    plt.show()

    X_Ground, Y_Ground = np.meshgrid(X_indices, Y_indices)
    X_Ground, Y_Ground = X_Ground.ravel(), Y_Ground.ravel()

    x_img, y_img = polynomialD2(x_GCP, y_GCP, X_GCP, Y_GCP, X_Ground, Y_Ground)
    x_rounded, y_rounded = np.round(x_img).astype(int), np.round(y_img).astype(int)

    def place_on_grid(values, valid_mask):
        output_matrix = np.zeros((Y_indices.size, X_indices.size), dtype=image_data.dtype)
        row_idx = np.searchsorted(Y_indices, Y_Ground)
        col_idx = np.searchsorted(X_indices, X_Ground)
        output_matrix[row_idx[valid_mask], col_idx[valid_mask]] = values[valid_mask]
        return output_matrix

    # Nearest neighbor
    nn_mask = ((y_rounded >= 0) & (y_rounded < image_data.shape[0]) &
               (x_rounded >= 0) & (x_rounded < image_data.shape[1]))
    nn_values = np.zeros(x_img.shape[0], dtype=image_data.dtype)
    nn_values[nn_mask] = image_data[y_rounded[nn_mask], x_rounded[nn_mask]][:, 0]
    nn_output = place_on_grid(nn_values, nn_mask)

    plt.imshow(nn_output, origin="lower", cmap="gray")
    plt.colorbar(label="Pixel Value")
    plt.title("Output Matrix Using Nearest Neighbor")
    plt.show()

    # Bilinear interpolation
    bl_mask = ((np.array(y_img) >= 0) & (np.array(y_img) < image_data.shape[0]) &
               (np.array(x_img) >= 0) & (np.array(x_img) < image_data.shape[1]))
    bl_values = np.zeros(x_img.shape[0], dtype=image_data.dtype)
    bl_values[bl_mask] = bilinear_interpolation_vectorized(
        image_data, np.array(y_img)[bl_mask], np.array(x_img)[bl_mask])
    bl_output = place_on_grid(bl_values, bl_mask)

    plt.imshow(bl_output, origin="lower", cmap="gray")
    plt.colorbar(label="Pixel Value")
    plt.title("Output Matrix Using Bilinear Interpolation")
    plt.show()


# ---------------------------------------------------------------- main ----

def _rmse_report(name, x_GCP, y_GCP, X_GCP, Y_GCP, x_ICP, y_ICP, X_ICP, Y_ICP, model_fn):
    x_icp_calc, y_icp_calc = model_fn(x_GCP, y_GCP, X_GCP, Y_GCP, X_ICP, Y_ICP)
    x_gcp_calc, y_gcp_calc = model_fn(x_GCP, y_GCP, X_GCP, Y_GCP, X_GCP, Y_GCP)

    rmse_icp, _, _ = calculate_RMSE(x_ICP, y_ICP, x_icp_calc, y_icp_calc)
    rmse_gcp, _, _ = calculate_RMSE(x_GCP, y_GCP, x_gcp_calc, y_gcp_calc)

    print(f"{name} GCP RMSE (fit residual): {rmse_gcp:.4f}")
    print(f"{name} ICP RMSE (independent check): {rmse_icp:.4f}")


def main():
    image_data = load_spot_image()
    show_image(image_data, "Spot Image")
    plot_histogram(image_data)

    points = load_control_points()
    plot_points(image_data, points)

    gcp_points, icp_points = split_control_points(points, train_fraction=0.67, seed=42)
    print(f"Control points: {len(points)} total -> {len(gcp_points)} GCP (fit) / "
          f"{len(icp_points)} ICP (test)")
    plot_gcp_icp(image_data, icp_points, gcp_points, points)

    x_GCP, y_GCP = gcp_points["x"].to_numpy(), gcp_points["y"].to_numpy()
    X_GCP, Y_GCP = gcp_points["X"].to_numpy(), gcp_points["Y"].to_numpy()
    x_ICP, y_ICP = icp_points["x"].to_numpy(), icp_points["y"].to_numpy()
    X_ICP, Y_ICP = icp_points["X"].to_numpy(), icp_points["Y"].to_numpy()

    print("=" * 60)
    _rmse_report("Conformal", x_GCP, y_GCP, X_GCP, Y_GCP, x_ICP, y_ICP, X_ICP, Y_ICP, conformal)
    _rmse_report("Affine", x_GCP, y_GCP, X_GCP, Y_GCP, x_ICP, y_ICP, X_ICP, Y_ICP, affine)
    _rmse_report("Polynomial Degree 2", x_GCP, y_GCP, X_GCP, Y_GCP, x_ICP, y_ICP, X_ICP, Y_ICP, polynomialD2)
    _rmse_report("Projective", x_GCP, y_GCP, X_GCP, Y_GCP, x_ICP, y_ICP, X_ICP, Y_ICP, projective)

    # Polynomial degree 3: one RMSE per combination of cubic terms included (see polynomialD3 docstring).
    x_ICP_d3, y_ICP_d3 = polynomialD3(x_GCP, y_GCP, X_GCP, Y_GCP, X_ICP, Y_ICP)
    x_GCP_d3, y_GCP_d3 = polynomialD3(x_GCP, y_GCP, X_GCP, Y_GCP, X_GCP, Y_GCP)
    for i in range(len(x_ICP_d3)):
        rmse_icp, _, _ = calculate_RMSE(x_ICP, y_ICP, x_ICP_d3[i], y_ICP_d3[i])
        rmse_gcp, _, _ = calculate_RMSE(x_GCP, y_GCP, x_GCP_d3[i], y_GCP_d3[i])
        print(f"Polynomial Degree 3 GCP RMSE (term-subset {i}): {rmse_gcp:.4f}")
        print(f"Polynomial Degree 3 ICP RMSE (term-subset {i}): {rmse_icp:.4f}")
    print("=" * 60)

    resample_to_ground_grid(image_data, x_GCP, y_GCP, X_GCP, Y_GCP)


if __name__ == "__main__":
    main()
