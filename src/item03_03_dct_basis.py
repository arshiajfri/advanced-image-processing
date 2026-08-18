"""Item 3.3: 2D Discrete Cosine Transform (DCT-II) basis functions for an N x N grid (N=8).

The DCT-II is the transform behind most lossy image/video codecs
(JPEG's 8x8 blocks use exactly this N=8 basis) because it concentrates
a natural image's energy into a small number of low-frequency
coefficients. The separable 2D basis image for frequency pair (u, v) is:

    B_uv(x, y) = alpha(u) * alpha(v)
                 * cos((2x+1)*u*pi / (2N)) * cos((2y+1)*v*pi / (2N))

where the normalization ``alpha(k) = sqrt(1/N)`` for k=0 and
``sqrt(2/N)`` otherwise makes the full basis set orthonormal.
"""

import numpy as np
import matplotlib.pyplot as plt


def generate_2d_dct_basis(grid_size):
    """Generate the N^2 2D DCT-II basis images for an N x N grid.

    Args:
        grid_size: Grid size N.

    Returns:
        A list of N^2 2D arrays, ordered row-major by (v_freq, u_freq).
    """
    spatial_indices = np.arange(grid_size)
    x_coords, y_coords = np.meshgrid(spatial_indices, spatial_indices)

    def alpha(k):
        """DCT-II orthonormality scaling factor."""
        return np.sqrt(1.0 / grid_size) if k == 0 else np.sqrt(2.0 / grid_size)

    basis_images = []
    for v_freq in range(grid_size):
        for u_freq in range(grid_size):
            basis_image = (alpha(u_freq) * alpha(v_freq) *
                           np.cos((2 * x_coords + 1) * u_freq * np.pi / (2 * grid_size)) *
                           np.cos((2 * y_coords + 1) * v_freq * np.pi / (2 * grid_size)))
            basis_images.append(basis_image)

    return basis_images


def visualize_dct_basis(grid_size):
    """Render the full N x N grid of DCT basis images as subplots.

    Args:
        grid_size: Grid size N; produces an N x N array of subplots.
    """
    basis_images = generate_2d_dct_basis(grid_size)

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12), tight_layout=True)

    min_intensity = min(img.min() for img in basis_images)
    max_intensity = max(img.max() for img in basis_images)

    for idx, ax in enumerate(axes.flat):
        ax.imshow(basis_images[idx], cmap="gray", vmin=min_intensity, vmax=max_intensity, interpolation="nearest")
        u_freq, v_freq = idx % grid_size, idx // grid_size
        ax.set_title(f"({u_freq},{v_freq})", fontsize=8, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(f"2D DCT Basis Functions ({grid_size}x{grid_size})", fontsize=14, fontweight="bold")
    plt.show()


if __name__ == "__main__":
    visualize_dct_basis(grid_size=8)
