"""Item 3.2: 2D Hartley basis functions for an N x N grid (N=8).

The Discrete Hartley Transform is a real-valued alternative to the
DFT built from the "cas" (cosine-and-sine) kernel:

    cas(theta) = cos(theta) + sin(theta)

Unlike the complex Fourier basis, every Hartley basis image is purely
real, and the transform is its own (self-)inverse up to scaling. The
separable 2D basis image for frequency pair (u, v) is:

    B_uv(x, y) = (1/N^2) * cas(2*pi*u*x/N) * cas(2*pi*v*y/N)
"""

import numpy as np
import matplotlib.pyplot as plt


def generate_2d_hartley_basis(grid_size):
    """Generate the N^2 2D Hartley ("cas") basis images for an N x N grid.

    Args:
        grid_size: Grid size N.

    Returns:
        A list of N^2 2D arrays, ordered row-major by (v_freq, u_freq).
    """
    spatial_indices = np.arange(grid_size)
    x_coords, y_coords = np.meshgrid(spatial_indices, spatial_indices)

    basis_images = []
    for v_freq in range(grid_size):
        for u_freq in range(grid_size):
            cas_x = (np.cos(2 * np.pi * u_freq * x_coords / grid_size) +
                     np.sin(2 * np.pi * u_freq * x_coords / grid_size))
            cas_y = (np.cos(2 * np.pi * v_freq * y_coords / grid_size) +
                     np.sin(2 * np.pi * v_freq * y_coords / grid_size))
            basis_image = (1.0 / (grid_size**2)) * cas_x * cas_y
            basis_images.append(basis_image)

    return basis_images


def visualize_hartley_basis(grid_size):
    """Render the full N x N grid of Hartley basis images as subplots.

    Args:
        grid_size: Grid size N; produces an N x N array of subplots.
    """
    basis_images = generate_2d_hartley_basis(grid_size)

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12), tight_layout=True)

    min_intensity = min(img.min() for img in basis_images)
    max_intensity = max(img.max() for img in basis_images)

    for idx, ax in enumerate(axes.flat):
        ax.imshow(basis_images[idx], cmap="gray", vmin=min_intensity, vmax=max_intensity, interpolation="nearest")
        u_freq, v_freq = idx % grid_size, idx // grid_size
        ax.set_title(f"({u_freq},{v_freq})", fontsize=8, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(f"2D Hartley Basis Functions ({grid_size}x{grid_size})", fontsize=14, fontweight="bold")
    plt.show()


if __name__ == "__main__":
    visualize_hartley_basis(grid_size=8)
