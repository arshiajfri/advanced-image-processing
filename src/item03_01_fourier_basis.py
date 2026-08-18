"""Item 3.1: 2D Fourier basis functions for an N x N grid (N=8)."""

import numpy as np
import matplotlib.pyplot as plt


def generate_2d_fourier_basis(grid_size):
    """Generate the N*N 2D Fourier (cosine) basis images for an N x N grid."""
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
    basis_images = generate_2d_fourier_basis(grid_size)

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12), tight_layout=True)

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
