"""Item 3.1: 2D Fourier basis functions for an N x N grid (N=8).

Every 2D transform in item 3 works the same way: an N x N image can be
written as a weighted sum of N^2 fixed "basis images", and the
transform coefficients are exactly those weights. This script renders
the N^2 basis images themselves for the 2D Discrete Fourier Transform,
so the underlying "vocabulary" the transform decomposes an image into
is directly visible.

The (u, v)-th separable-cosine Fourier basis image is:

    B_uv(x, y) = cos(2*pi * (u*x/N + v*y/N))    for x, y in [0, N)

which is the real part of the complex exponential basis
``exp(2*pi*i*(ux+vy)/N)`` used by the standard DFT.
"""

import numpy as np
import matplotlib.pyplot as plt


def generate_2d_fourier_basis(grid_size):
    """Generate the N^2 2D Fourier (cosine) basis images for an N x N grid.

    Args:
        grid_size: Grid size N (the basis images are N x N, and there
            are N^2 of them, one per (horizontal, vertical) wavenumber
            pair).

    Returns:
        A list of N^2 2D arrays, ordered row-major by
        (vertical_wavenumber, horizontal_wavenumber).
    """
    spatial_indices = np.arange(grid_size)
    x_coords, y_coords = np.meshgrid(spatial_indices, spatial_indices)

    basis_images = []
    for vertical_wavenumber in range(grid_size):
        for horizontal_wavenumber in range(grid_size):
            basis_image = np.cos(2 * np.pi * (
                horizontal_wavenumber * x_coords / grid_size +
                vertical_wavenumber * y_coords / grid_size
            ))
            basis_images.append(basis_image)

    return basis_images


def visualize_fourier_basis(grid_size):
    """Render the full N x N grid of Fourier basis images as subplots.

    Args:
        grid_size: Grid size N; produces an N x N array of subplots.
    """
    basis_images = generate_2d_fourier_basis(grid_size)

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12), tight_layout=True)

    # Share one grayscale range across every subplot so relative
    # amplitude is comparable at a glance instead of each panel
    # being independently auto-scaled.
    min_intensity = min(img.min() for img in basis_images)
    max_intensity = max(img.max() for img in basis_images)

    for idx, ax in enumerate(axes.flat):
        ax.imshow(basis_images[idx], cmap="gray", vmin=min_intensity, vmax=max_intensity, interpolation="nearest")
        kx, ky = idx % grid_size, idx // grid_size
        ax.set_title(f"({kx},{ky})", fontsize=8, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(f"2D Fourier Basis Functions ({grid_size}x{grid_size})", fontsize=14, fontweight="bold")
    plt.show()


if __name__ == "__main__":
    visualize_fourier_basis(grid_size=8)
