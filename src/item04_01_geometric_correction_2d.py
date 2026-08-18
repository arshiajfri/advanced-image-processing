"""Item 4: Geometric correction of the SPOT image (2D models).

Fits 2D Conformal, Affine, Polynomial (degree 2 and 3), and Projective
transforms from image (x, y) to ground (X, Y) coordinates using the
control points in Image_03_Spot_Coordinates.txt. 67% of the points are
used to build each model (GCPs) and the remaining 33% are held out as
Independent Check Points (ICPs) to report each model's RMSE accuracy,
per the assignment spec. The fitted degree-2 polynomial is then used
to resample the image onto a regular ground grid, both with nearest
neighbor and with bilinear interpolation.

Every model below is fit the same way: each is linear (or linearizable)
in its unknown coefficients, so a design matrix A and observation
vector L are assembled from the GCP coordinates such that A @ X = L,
and the coefficient vector X is recovered by ordinary least squares
(the normal-equation form ``X = inv(A.T @ A) @ A.T @ L``). The models
differ only in how many terms go into A -- more terms (higher
polynomial degree) fit the training points more tightly but risk
overfitting and numerical instability, which is exactly what the
held-out ICP accuracy check below is designed to catch.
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
    """Load the SPOT scene as a BGR array (OpenCV's native channel order)."""
    return cv2.imread(str(data_path("Imag_03_Spot.jpg")))


def load_control_points():
    """Load and sort the surveyed ground-control-point table.

    Returns:
        A DataFrame with columns ["No", "x", "y", "X", "Y", "Z"]:
        "No" is the point ID, lowercase (x, y) are image pixel
        coordinates, uppercase (X, Y, Z) are the corresponding
        surveyed ground coordinates, sorted by "No".
    """
    points = pd.read_csv(
        data_path("Image_03_Spot_Coordinates.txt"),
        header=None,
        sep=r"\s+",
        names=["No", "x", "y", "X", "Y", "Z"],
    )
    return points.sort_values("No").reset_index(drop=True)


# ------------------------------------------------------------- Plots ----
# The functions in this section are presentation-only: they visualize
# inputs/outputs (the raw scene, its histogram, GCP/ICP placement, and
# residual vectors) and have no effect on any fitted model's accuracy.

def show_image(image_data, title="Spot Image"):
    """Display a single-band or grayscale-styled image with a colorbar."""
    plt.imshow(image_data, cmap="gray")
    colorbar = plt.colorbar(orientation="vertical")
    colorbar.set_label("Pixel Intensity", fontsize=14, weight="bold")
    plt.title(title, fontsize=15, color="black", weight="bold")
    plt.axis("off")
    plt.show()


def plot_histogram(image_data):
    """Plot a 256-bin pixel-intensity histogram of the raw image array."""
    plt.hist(image_data.ravel(), bins=256, range=[0, 256], color="purple", edgecolor="black", alpha=0.7)
    plt.title("Grayscale Image Histogram", fontsize=16, fontweight="bold", color="black")
    plt.xlabel("Pixel Intensity", fontsize=14, color="darkslategray")
    plt.ylabel("Frequency", fontsize=14, color="darkslategray")
    plt.grid()
    plt.show()


def _annotate_points(points):
    """Label each point on the current plot axes with its point "No"."""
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
    """Compute the positional Root Mean Square Error between observed and model-predicted points.

    Args:
        observed_x, observed_y: True (surveyed) coordinates.
        calculated_x, calculated_y: Model-predicted coordinates at the
            same points.

    Returns:
        A 3-tuple ``(rmse, dr_x, dr_y)``: the scalar 2D positional
        RMSE (Bessel-corrected, N-1), and the signed per-point x/y
        residual vectors (calculated - observed) used elsewhere to
        draw residual/error vectors on the image.
    """
    dr_x = calculated_x - observed_x
    dr_y = calculated_y - observed_y
    residuals = np.sqrt(dr_x**2 + dr_y**2)
    rmse = np.sqrt(np.sum(residuals**2) / (len(residuals) - 1))
    return rmse, dr_x, dr_y


# --------------------------------------------------------- 2D models ----
# Each model below has the same calling convention:
#   model(x_GCP, y_GCP, X_GCP, Y_GCP, X_coord, Y_coord)
# fitting from n ground control points (image (x_GCP, y_GCP) <-> ground
# (X_GCP, Y_GCP)) via ordinary least squares, then evaluating the
# fitted model at arbitrary ground coordinates (X_coord, Y_coord) to
# predict the corresponding image coordinates. Each stacks the n
# x-equations on top of n y-equations into one 2n-row design matrix A
# and observation vector L, then solves the normal equations
# ``X = inv(A.T @ A) @ A.T @ L`` for the model's coefficients.

def conformal(x_GCP, y_GCP, X_GCP, Y_GCP, X_coord, Y_coord):
    """4-parameter Conformal (similarity) transform: uniform scale + rotation + translation.

    x = a*X + b*Y + c
    y = -b*X + a*Y + d

    The tightly coupled (a, b) pair enforces that scale and rotation
    are identical in both axes (no shear, no independent x/y
    scaling) -- the fewest degrees of freedom of any model here, so
    it is the most robust to noisy GCPs but the least able to absorb
    genuine non-rigid distortion in the scene.

    Args:
        x_GCP, y_GCP: Image-space coordinates of the n control points
            used to fit the model.
        X_GCP, Y_GCP: Corresponding ground-space coordinates.
        X_coord, Y_coord: Ground coordinates to evaluate the fitted
            model at (may be the same GCPs, for a fit-residual check,
            or held-out ICPs, for an independent accuracy check).

    Returns:
        Predicted image-space ``(x_coord_calc, y_coord_calc)``.
    """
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
    """6-parameter Affine transform: independent per-axis scale/shear/rotation + translation.

    x = a1*X + a2*Y + a3
    y = b1*X + b2*Y + b3

    Unlike the Conformal model, x and y each get an independent
    linear combination of (X, Y) -- so this can absorb shear and
    non-uniform scaling, at the cost of 2 more degrees of freedom.

    Args:
        x_GCP, y_GCP, X_GCP, Y_GCP: Control-point coordinates used to
            fit the model (image-space, ground-space respectively).
        X_coord, Y_coord: Ground coordinates to evaluate the model at.

    Returns:
        Predicted image-space ``(x_coord_calc, y_coord_calc)``.
    """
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
    """6-parameter Affine transform in the *inverse* direction of affine(): ground -> image.

    X = a1*x + a2*y + a3
    Y = b1*x + b2*y + b3

    Used to map the image's corner pixels into approximate ground
    coordinates (to lay out a ground-space resampling grid) and, more
    generally, wherever an image coordinate needs to be predicted
    from a ground coordinate rather than the reverse.

    Args:
        x_GCP, y_GCP, X_GCP, Y_GCP: Control-point coordinates used to
            fit the model.
        X_coord, Y_coord: Image-space coordinates to evaluate the
            (inverse-direction) model at.

    Returns:
        Predicted ground-space ``(X_coord_calc, Y_coord_calc)``
        (despite the generic parameter names, inherited from the
        shared calling convention).
    """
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
    """2nd-degree bivariate polynomial transform (12 coefficients total).

    x = a00 + a10*X + a01*Y + a20*X^2 + a11*X*Y + a02*Y^2
    y = b00 + b10*X + b01*Y + b20*X^2 + b11*X*Y + b02*Y^2

    Adds every quadratic cross-term of X and Y on top of the affine
    terms, letting the model absorb smoothly-varying (e.g. terrain- or
    sensor-geometry-induced) nonlinear distortion that a purely linear
    model cannot. In practice (see README validation results) this is
    the best-fitting 2D model here -- enough flexibility to track real
    distortion without the numerical fragility of the degree-3 model.

    Args:
        x_GCP, y_GCP, X_GCP, Y_GCP: Control-point coordinates used to
            fit the model.
        X_coord, Y_coord: Ground coordinates to evaluate the model at.

    Returns:
        Predicted image-space ``(x_coord_calc, y_coord_calc)``.
    """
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

    Extends polynomialD2 with the four cubic cross-terms
    (Y^3, X^2*Y, X*Y^2, X^3). Rather than fitting a single model with
    all four cubic terms included, this enumerates every non-empty
    subset of them (15 subsets total: C(4,1) + C(4,2) + C(4,3) +
    C(4,4)) on top of the fixed degree-<=2 terms, fitting and
    returning one model per subset. This lets the caller compare
    which combination of cubic terms actually improves ICP accuracy
    versus which ones overfit -- a genuine model-selection sweep
    rather than a single fixed degree-3 fit.

    Kept exactly as originally written: this combinatorial-subset
    design is the original author's, and is left untouched here.

    Args:
        x_GCP, y_GCP, X_GCP, Y_GCP: Control-point coordinates used to
            fit each candidate model.
        X_coord, Y_coord: Ground coordinates to evaluate every
            candidate model at.

    Returns:
        A 2-tuple ``(x_coord_calc, y_coord_calc)`` of *lists*, one
        entry per cubic-term subset (15 entries), each entry itself an
        array of predicted coordinates for every point in
        ``(X_coord, Y_coord)``.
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
    """8-parameter Projective (homography) transform.

    x = (a1*X + a2*Y + a3) / (c1*X + c2*Y + 1)
    y = (b1*X + b2*Y + b3) / (c1*X + c2*Y + 1)

    Models the true perspective (central) projection of a flat ground
    plane onto the image, including the "vanishing point" convergence
    a pure polynomial model cannot represent. The shared denominator
    (c1, c2) is what distinguishes this from the affine model and is
    solved for directly by moving the ``-x*X``/``-x*Y`` (resp. y)
    cross-terms into the linear design matrix -- the standard
    linearization of the otherwise-nonlinear homography equations.

    Args:
        x_GCP, y_GCP, X_GCP, Y_GCP: Control-point coordinates used to
            fit the model.
        X_coord, Y_coord: Ground coordinates to evaluate the model at.

    Returns:
        Predicted image-space ``(x_coord_calc, y_coord_calc)``.
    """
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
    """Bilinear resampling of a single-channel-indexed image at fractional (x, y) coordinates.

    For each query point, takes a weighted average of the 4 pixels
    surrounding its fractional coordinate, with weights proportional
    to proximity -- the standard radiometric resampling method the
    assignment requires (as opposed to simply rounding to the nearest
    integer pixel, which the "nearest neighbor" pathway alongside this
    one does instead).

    Args:
        image_data: Source image array, shape (H, W, C) -- only
            channel 0 is sampled. Internally padded by one row/column
            (edge-replicated) so points exactly on the bottom/right
            border still have 4 valid neighbors.
        x_img: Fractional row-index query coordinates (1D array).
        y_img: Fractional column-index query coordinates (1D array,
            same length as ``x_img``).

    Returns:
        1D integer array of resampled pixel values, one per query point.
    """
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
    """Resample the source image onto a regular 10-meter ground-space grid.

    This is "indirect" (backward) resampling, the standard approach:
    rather than projecting each source pixel forward into ground
    space (which would leave gaps), it walks every *output* grid cell,
    maps it backward into image space via the fitted degree-2
    polynomial model, and pulls a pixel value from there -- guaranteeing
    every output cell gets filled. Nearest-neighbor (fast, blocky) and
    bilinear interpolation (smoother, the assignment's required
    method) are both produced for comparison.

    Args:
        image_data: Source image array, shape (H, W, C).
        x_GCP, y_GCP, X_GCP, Y_GCP: The GCP subset used to fit both
            the corner-projecting affine_backward() model and the
            grid-sampling polynomialD2() model.
    """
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
    """Fit ``model_fn``, print its GCP (fit-residual) and ICP (independent-check) RMSE.

    Args:
        name: Human-readable model name, for the printed report.
        x_GCP, y_GCP, X_GCP, Y_GCP: GCP coordinates used to fit the model.
        x_ICP, y_ICP, X_ICP, Y_ICP: Held-out ICP coordinates used to
            independently evaluate it.
        model_fn: One of the model functions above, matching the
            ``model(x_GCP, y_GCP, X_GCP, Y_GCP, X_coord, Y_coord)``
            calling convention.
    """
    x_icp_calc, y_icp_calc = model_fn(x_GCP, y_GCP, X_GCP, Y_GCP, X_ICP, Y_ICP)
    x_gcp_calc, y_gcp_calc = model_fn(x_GCP, y_GCP, X_GCP, Y_GCP, X_GCP, Y_GCP)

    rmse_icp, _, _ = calculate_RMSE(x_ICP, y_ICP, x_icp_calc, y_icp_calc)
    rmse_gcp, _, _ = calculate_RMSE(x_GCP, y_GCP, x_gcp_calc, y_gcp_calc)

    print(f"{name} GCP RMSE (fit residual): {rmse_gcp:.4f}")
    print(f"{name} ICP RMSE (independent check): {rmse_icp:.4f}")


def main():
    """Fit every 2D model, report GCP/ICP RMSE for each, then resample the image to ground space."""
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
