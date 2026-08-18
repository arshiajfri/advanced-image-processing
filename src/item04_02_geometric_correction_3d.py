"""Item 4: Geometric correction of the SPOT image (3D models).

Fits 3D Affine, 3D Global Polynomial (degree 2), and full Direct
Linear Transformation (DLT) models from image (x, y) to ground
(X, Y, Z) coordinates, using a Digital Elevation Model (DEM) to supply
the missing Z at each ground point. Adding elevation as a third
predictor lets these models account for terrain-relief displacement
(the apparent shift of features due to elevation differences, which a
purely 2D model conflates with genuine planimetric error) -- which is
exactly why the 3D degree-2 polynomial outperforms every 2D model in
this project's validation results (see the top-level README).

Reuses the I/O, plotting, RMSE, GCP/ICP split, and bilinear-resampling
helpers from item04_01_geometric_correction_2d.py rather than
duplicating them; run this from within the repository (not copied out
standalone) so that import resolves.
"""

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from common.paths import data_path
from common.gcp import split_control_points
from item04_01_geometric_correction_2d import (
    load_spot_image,
    load_control_points,
    show_image,
    plot_histogram,
    plot_points,
    plot_gcp_icp,
    calculate_RMSE,
    affine_backward,
    polynomialD2,
    bilinear_interpolation_vectorized,
)


# --------------------------------------------------------- 3D models ----
# Each model below extends its 2D counterpart in item04_01 with a Z
# term, fit the same way: stack the design matrix/observation vector
# and solve the normal equations by ordinary least squares.

def affine3D(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_coord, Y_coord, Z_coord):
    """8-parameter 3D Affine transform: adds an elevation term to the 2D affine model.

    x = a1*X + a2*Y + a3*Z + a4
    y = b1*X + b2*Y + b3*Z + b4

    Args:
        x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP: Control-point coordinates
            (image-space x/y, ground-space X/Y/Z) used to fit the model.
        X_coord, Y_coord, Z_coord: Ground coordinates (with DEM-derived
            elevation) to evaluate the model at.

    Returns:
        Predicted image-space ``(x_coord_calc, y_coord_calc)``.
    """
    n = x_GCP.shape[0]
    L = np.concatenate((x_GCP, y_GCP))

    A = np.zeros((2 * n, 8))
    for i in range(2 * n):
        if i < n:
            A[i, :] = [X_GCP[i], Y_GCP[i], Z_GCP[i], 1, 0, 0, 0, 0]
        else:
            j = i - n
            A[i, :] = [0, 0, 0, 0, X_GCP[j], Y_GCP[j], Z_GCP[j], 1]

    X = np.dot(np.linalg.inv(np.dot(A.T, A)), np.dot(A.T, L))
    a1, a2, a3, a4, b1, b2, b3, b4 = X

    x_coord_calc = a1 * X_coord + a2 * Y_coord + a3 * Z_coord + a4
    y_coord_calc = b1 * X_coord + b2 * Y_coord + b3 * Z_coord + b4
    return x_coord_calc, y_coord_calc


def polynomial3DD2(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_coord, Y_coord, Z_coord):
    """20-parameter 3D Global Polynomial (degree 2) transform.

    x = a00 + a10*X + a01*Y + a001*Z + a20*X^2 + a02*Y^2 + a002*Z^2
           + a11*X*Y + a101*X*Z + a011*Y*Z
    y = (same form with the b-coefficients)

    Every quadratic term in X, Y, and Z (including cross-terms between
    elevation and planimetric position), analogous to polynomialD2 in
    the 2D script but one dimension richer. Empirically the
    best-performing model in this project (see README) -- it has
    enough flexibility to track both planimetric and relief-induced
    distortion without the DLT's central-projection assumption.

    Args:
        x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP: Control-point coordinates
            used to fit the model.
        X_coord, Y_coord, Z_coord: Ground coordinates to evaluate the
            model at.

    Returns:
        Predicted image-space ``(x_coord_calc, y_coord_calc)``.
    """
    n = x_GCP.shape[0]
    L = np.concatenate((x_GCP, y_GCP))

    A = np.zeros((2 * n, 20))
    for i in range(2 * n):
        if i < n:
            A[i, :] = [1, X_GCP[i], Y_GCP[i], Z_GCP[i], X_GCP[i]**2, Y_GCP[i]**2, Z_GCP[i]**2,
                       X_GCP[i] * Y_GCP[i], X_GCP[i] * Z_GCP[i], Y_GCP[i] * Z_GCP[i]] + [0] * 10
        else:
            j = i - n
            A[i, :] = [0] * 10 + [1, X_GCP[j], Y_GCP[j], Z_GCP[j], X_GCP[j]**2, Y_GCP[j]**2, Z_GCP[j]**2,
                                   X_GCP[j] * Y_GCP[j], X_GCP[j] * Z_GCP[j], Y_GCP[j] * Z_GCP[j]]

    N = np.dot(A.T, A)
    S = np.dot(A.T, L)
    X = np.dot(np.linalg.inv(N), S)
    a00, a10, a01, a001, a20, a02, a002, a11, a101, a011, \
        b00, b10, b01, b001, b20, b02, b002, b11, b101, b011 = X

    x_coord_calc = (a00 + a10 * X_coord + a01 * Y_coord + a001 * Z_coord +
                     a20 * (X_coord**2) + a02 * (Y_coord**2) + a002 * (Z_coord**2) +
                     a11 * (X_coord * Y_coord) + a101 * (X_coord * Z_coord) + a011 * (Y_coord * Z_coord))
    y_coord_calc = (b00 + b10 * X_coord + b01 * Y_coord + b001 * Z_coord +
                     b20 * (X_coord**2) + b02 * (Y_coord**2) + b002 * (Z_coord**2) +
                     b11 * (X_coord * Y_coord) + b101 * (X_coord * Z_coord) + b011 * (Y_coord * Z_coord))
    return x_coord_calc, y_coord_calc


def DLT(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_coord, Y_coord, Z_coord):
    """11-parameter Direct Linear Transformation (DLT): full 3D central-projection model.

    x = (a1*X + a2*Y + a3*Z + a4) / (c1*X + c2*Y + c3*Z + 1)
    y = (b1*X + b2*Y + b3*Z + b4) / (c1*X + c2*Y + c3*Z + 1)

    The classical photogrammetric/computer-vision camera model: a true
    3D perspective projection (the 3D analogue of the 2D projective
    transform), linearized the same way -- the denominator's cross
    terms are moved into the design matrix so the whole system remains
    solvable by ordinary least squares despite being a ratio of linear
    functions.

    Args:
        x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP: Control-point coordinates
            used to fit the model.
        X_coord, Y_coord, Z_coord: Ground coordinates to evaluate the
            model at.

    Returns:
        Predicted image-space ``(x_coord_calc, y_coord_calc)``.
    """
    n = x_GCP.shape[0]
    L = np.concatenate((x_GCP, y_GCP))

    A = np.zeros((2 * n, 11))
    for i in range(2 * n):
        if i < n:
            A[i, :] = [X_GCP[i], Y_GCP[i], Z_GCP[i], 1, 0, 0, 0, 0,
                       -x_GCP[i] * X_GCP[i], -x_GCP[i] * Y_GCP[i], -x_GCP[i] * Z_GCP[i]]
        else:
            j = i - n
            A[i, :] = [0, 0, 0, 0, X_GCP[j], Y_GCP[j], Z_GCP[j], 1,
                       -y_GCP[j] * X_GCP[j], -y_GCP[j] * Y_GCP[j], -y_GCP[j] * Z_GCP[j]]

    X = np.dot(np.linalg.inv(np.dot(A.T, A)), np.dot(A.T, L))
    a1, a2, a3, a4, b1, b2, b3, b4, c1, c2, c3 = X

    x_coord_calc = (a1 * X_coord + a2 * Y_coord + a3 * Z_coord + a4) / (c1 * X_coord + c2 * Y_coord + c3 * Z_coord + 1)
    y_coord_calc = (b1 * X_coord + b2 * Y_coord + b3 * Z_coord + b4) / (c1 * X_coord + c2 * Y_coord + c3 * Z_coord + 1)
    return x_coord_calc, y_coord_calc


# ---------------------------------------------------------------- DEM ----

def load_dem():
    """Open the DEM raster (caller is responsible for closing it, e.g. via ``with``)."""
    return rasterio.open(data_path("DEM.tif"))


def sample_dem_at_ground_points(dem_dataset, dem_data, X_Ground, Y_Ground):
    """Look up terrain elevation at arbitrary ground coordinates via bilinear DEM sampling.

    Args:
        dem_dataset: Open rasterio dataset for the DEM (used for its
            affine geotransform).
        dem_data: The DEM's first band as a 2D array (row, col) -> elevation.
        X_Ground, Y_Ground: Ground-space query coordinates (same CRS
            as the DEM).

    Returns:
        1D array of bilinearly-interpolated elevation values, one per
        query point.
    """
    # The DEM's inverse geotransform maps ground (X, Y) -> fractional
    # (col, row); reusing the 2D script's bilinear helper (which
    # indexes as [row, col, channel]) needs a trailing channel axis
    # since the DEM, unlike the SPOT image, has no color channels.
    cols, rows = ~dem_dataset.transform * (X_Ground, Y_Ground)
    return bilinear_interpolation_vectorized(dem_data[:, :, np.newaxis], rows, cols)


# --------------------------------------------------------------- RMSE ----

def _rmse_3d_report(name, x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP,
                     x_ICP, y_ICP, X_ICP, Y_ICP, Z_ICP, model_fn):
    """Fit a 3D ``model_fn``, print and return its GCP/ICP RMSE.

    Args:
        name: Human-readable model name, for the printed report.
        x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP: GCP coordinates used to fit.
        x_ICP, y_ICP, X_ICP, Y_ICP, Z_ICP: Held-out ICP coordinates
            used to independently evaluate the fit.
        model_fn: One of the 3D model functions above.

    Returns:
        A ``(rmse_gcp, rmse_icp)`` tuple of scalar RMSE values.
    """
    x_icp_calc, y_icp_calc = model_fn(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_ICP, Y_ICP, Z_ICP)
    x_gcp_calc, y_gcp_calc = model_fn(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_GCP, Y_GCP, Z_GCP)

    rmse_icp, _, _ = calculate_RMSE(x_ICP, y_ICP, x_icp_calc, y_icp_calc)
    rmse_gcp, _, _ = calculate_RMSE(x_GCP, y_GCP, x_gcp_calc, y_gcp_calc)

    print(f"{name} GCP RMSE (fit residual): {rmse_gcp:.4f}")
    print(f"{name} ICP RMSE (independent check): {rmse_icp:.4f}")
    return rmse_gcp, rmse_icp


def plot_rmse_comparison(models, gcp_rmse, icp_rmse):
    """Render a grouped bar chart comparing each 3D model's GCP vs. ICP RMSE.

    Args:
        models: List of model display names, in the same order as
            ``gcp_rmse``/``icp_rmse``.
        gcp_rmse: Fit-residual RMSE per model.
        icp_rmse: Independent-check RMSE per model.
    """
    x = np.arange(len(models))
    bar_width = 0.35

    fig, ax = plt.subplots()
    rects1 = ax.bar(x - bar_width / 2, icp_rmse, bar_width, label="ICP", color="skyblue", edgecolor="black")
    rects2 = ax.bar(x + bar_width / 2, gcp_rmse, bar_width, label="GCP", color="salmon", edgecolor="black")

    ax.set_xlabel("Methods", fontsize=12)
    ax.set_ylabel("RMSE", fontsize=12)
    ax.set_title("RMSE Comparison for ICP and GCP Across Methods", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.legend(fontsize=11)

    for rects in (rects1, rects2):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.2f}", xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10)

    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- main ----

def main():
    """Fit every 3D model, report GCP/ICP RMSE for each, then resample the image to ground space."""
    image_data = load_spot_image()
    points = load_control_points()
    gcp_points, icp_points = split_control_points(points, train_fraction=0.67, seed=42)

    x_GCP, y_GCP = gcp_points["x"].to_numpy(), gcp_points["y"].to_numpy()
    X_GCP, Y_GCP, Z_GCP = gcp_points["X"].to_numpy(), gcp_points["Y"].to_numpy(), gcp_points["Z"].to_numpy()
    x_ICP, y_ICP = icp_points["x"].to_numpy(), icp_points["y"].to_numpy()
    X_ICP, Y_ICP, Z_ICP = icp_points["X"].to_numpy(), icp_points["Y"].to_numpy(), icp_points["Z"].to_numpy()

    # Ground rectangle covering the image footprint, and the DEM within it.
    x_corners = np.array([0, 0, image_data.shape[0], image_data.shape[0]])
    y_corners = np.array([0, image_data.shape[1], image_data.shape[1], 0])
    X_corners, Y_corners = affine_backward(x_GCP, y_GCP, X_GCP, Y_GCP, x_corners, y_corners)
    X_corners, Y_corners = np.round(X_corners), np.round(Y_corners)

    X_indices = np.arange(X_corners.min() - 10, X_corners.max() + 10, 10)
    Y_indices = np.arange(Y_corners.min() - 10, Y_corners.max() + 10, 10)
    X_Ground, Y_Ground = np.meshgrid(X_indices, Y_indices)
    X_Ground, Y_Ground = X_Ground.ravel(), Y_Ground.ravel()

    with load_dem() as dem_dataset:
        dem_data = dem_dataset.read(1)
        show_image(dem_data, "DEM")
        Z_Ground = sample_dem_at_ground_points(dem_dataset, dem_data, X_Ground, Y_Ground)

    print("=" * 60)
    models = ["Affine 3D", "DLT", "Global Polynomial 3D"]
    gcp_rmse, icp_rmse = [], []
    for name, model_fn in [("Affine 3D", affine3D), ("DLT", DLT), ("Global Polynomial 3D", polynomial3DD2)]:
        rmse_gcp, rmse_icp = _rmse_3d_report(name, x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP,
                                              x_ICP, y_ICP, X_ICP, Y_ICP, Z_ICP, model_fn)
        gcp_rmse.append(rmse_gcp)
        icp_rmse.append(rmse_icp)
    print("=" * 60)

    plot_rmse_comparison(models, gcp_rmse, icp_rmse)

    # Resample the image onto the ground grid using the 3D degree-2 polynomial.
    x_img, y_img = polynomial3DD2(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_Ground, Y_Ground, Z_Ground)
    x_rounded, y_rounded = np.round(x_img).astype(int), np.round(y_img).astype(int)

    nn_mask = ((y_rounded >= 0) & (y_rounded < image_data.shape[0]) &
               (x_rounded >= 0) & (x_rounded < image_data.shape[1]))
    nn_values = np.zeros(x_img.shape[0], dtype=image_data.dtype)
    nn_values[nn_mask] = image_data[y_rounded[nn_mask], x_rounded[nn_mask]][:, 0]

    output_matrix = np.zeros((Y_indices.size, X_indices.size), dtype=image_data.dtype)
    row_idx = np.searchsorted(Y_indices, Y_Ground)
    col_idx = np.searchsorted(X_indices, X_Ground)
    output_matrix[row_idx[nn_mask], col_idx[nn_mask]] = nn_values[nn_mask]

    plt.imshow(output_matrix, origin="lower", cmap="gray")
    plt.colorbar(label="Pixel Value")
    plt.title("Output Matrix Using Nearest Neighbor (3D Polynomial)")
    plt.show()

    bl_mask = ((np.array(y_img) >= 0) & (np.array(y_img) < image_data.shape[0]) &
               (np.array(x_img) >= 0) & (np.array(x_img) < image_data.shape[1]))
    bl_values = np.zeros(x_img.shape[0], dtype=image_data.dtype)
    bl_values[bl_mask] = bilinear_interpolation_vectorized(
        image_data, np.array(y_img)[bl_mask], np.array(x_img)[bl_mask])

    output_matrix_bl = np.zeros((Y_indices.size, X_indices.size), dtype=image_data.dtype)
    output_matrix_bl[row_idx[bl_mask], col_idx[bl_mask]] = bl_values[bl_mask]

    plt.imshow(output_matrix_bl, origin="lower", cmap="gray")
    plt.colorbar(label="Pixel Value")
    plt.title("Output Matrix Using Bilinear Interpolation (3D Polynomial)")
    plt.show()


if __name__ == "__main__":
    main()
