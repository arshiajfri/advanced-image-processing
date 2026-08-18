"""Item 3.6: 2D Haar wavelet basis functions for an N x N grid (N=8)."""

import numpy as np
import matplotlib.pyplot as plt


def haar_matrix(n):
    """Generate an N x N (orthonormal) Haar wavelet matrix recursively (N must be a power of 2)."""
    if n == 2:
        return np.array([[1, 1], [1, -1]]) / np.sqrt(2)

    h = haar_matrix(n // 2)
    i = np.eye(n // 2)

    upper = np.kron(h, [1, 1]) / np.sqrt(2)
    lower = np.kron(i, [1, -1]) / np.sqrt(2)

    return np.vstack((upper, lower))


def haar_basis_2d(n):
    """Generate the N*N 2D Haar basis images for an N x N grid."""
    h = haar_matrix(n)
    return [np.outer(h[i], h[j]) for i in range(n) for j in range(n)]


def plot_haar_basis_2d(n):
    basis_functions = haar_basis_2d(n)

    fig, axs = plt.subplots(n, n, figsize=(12, 12))

    min_val = min(np.min(basis) for basis in basis_functions)
    max_val = max(np.max(basis) for basis in basis_functions)

    for idx, ax in enumerate(axs.flat):
        ax.imshow(basis_functions[idx], cmap="gray", vmin=min_val, vmax=max_val, interpolation="none")
        u_freq, v_freq = idx % n, idx // n
        ax.set_title(f"({u_freq},{v_freq})", fontsize=8, pad=2)
        ax.axis("off")

    plt.suptitle(f"2D Haar Wavelet Basis Functions ({n}x{n})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_haar_basis_2d(n=8)
