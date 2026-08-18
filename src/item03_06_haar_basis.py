"""Item 3.6: 2D Haar wavelet basis functions for an N x N grid (N=8).

The Haar transform is the simplest orthonormal wavelet basis: each
basis vector is a normalized, localized step function (a single
sign change, or none), giving it -- unlike Fourier/DCT/DST, whose
basis functions span the entire signal -- multi-resolution, spatially
localized support. The N x N Haar matrix is built recursively: each
recursion combines a coarser (N/2)-point Haar matrix (the
"approximation" half) with a set of localized +-1/sqrt(2) detail
vectors (the "difference" half) at the current scale.
"""

import numpy as np
import matplotlib.pyplot as plt


def haar_matrix(n):
    """Recursively construct an N x N orthonormal Haar wavelet matrix.

    Args:
        n: Matrix size, must be a power of 2.

    Returns:
        An N x N orthonormal array (H @ H.T == I): the top half holds
        progressively coarser "averaging" rows, the bottom half holds
        localized "differencing" rows at the current scale.
    """
    if n == 2:
        return np.array([[1, 1], [1, -1]]) / np.sqrt(2)

    h = haar_matrix(n // 2)
    i = np.eye(n // 2)

    upper = np.kron(h, [1, 1]) / np.sqrt(2)
    lower = np.kron(i, [1, -1]) / np.sqrt(2)

    return np.vstack((upper, lower))


def haar_basis_2d(n):
    """Generate the N^2 2D Haar basis images for an N x N grid.

    Args:
        n: Grid size N.

    Returns:
        A list of N^2 2D arrays: basis[i*N + j] = outer(H[i], H[j]).
    """
    h = haar_matrix(n)
    return [np.outer(h[i], h[j]) for i in range(n) for j in range(n)]


def plot_haar_basis_2d(n):
    """Render the full N x N grid of Haar basis images as subplots.

    Args:
        n: Grid size N; produces an N x N array of subplots.
    """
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
