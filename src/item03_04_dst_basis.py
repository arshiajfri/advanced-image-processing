"""Item 3.4: 2D Discrete Sine Transform (DST-I) basis functions for an N x N grid (N=8)."""

import numpy as np
import matplotlib.pyplot as plt


def generate_2d_dst_basis(grid_size):
    """Generate the N*N 2D DST-I basis images for an N x N grid."""
    spatial_indices = np.arange(grid_size)
    x_coords, y_coords = np.meshgrid(spatial_indices, spatial_indices)

    def beta(_k):
        return np.sqrt(2.0 / (grid_size + 1))

    basis_images = []
    for v_freq in range(grid_size):
        for u_freq in range(grid_size):
            basis_image = (beta(u_freq) * beta(v_freq) *
                           np.sin((x_coords + 1) * (u_freq + 1) * np.pi / (grid_size + 1)) *
                           np.sin((y_coords + 1) * (v_freq + 1) * np.pi / (grid_size + 1)))
            basis_images.append(basis_image)

    return basis_images


def visualize_dst_basis(grid_size):
    basis_images = generate_2d_dst_basis(grid_size)

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12), tight_layout=True)

    min_intensity = min(img.min() for img in basis_images)
    max_intensity = max(img.max() for img in basis_images)

    for idx, ax in enumerate(axes.flat):
        ax.imshow(basis_images[idx], cmap="gray", vmin=min_intensity, vmax=max_intensity, interpolation="nearest")
        u_freq, v_freq = idx % grid_size, idx // grid_size
        ax.set_title(f"({u_freq},{v_freq})", fontsize=8, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(f"2D DST Basis Functions ({grid_size}x{grid_size})", fontsize=14, fontweight="bold")
    plt.show()


if __name__ == "__main__":
    visualize_dst_basis(grid_size=8)
