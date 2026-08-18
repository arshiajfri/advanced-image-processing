"""Item 3.7: 2D generic Wavelet transform basis functions for an N x N grid (N=8).

Distinct from item 3.6 (Haar): this uses the 4-tap Daubechies-2 (db2)
orthogonal wavelet filter instead of the 2-tap Haar filter, built as
a circulant one-level DWT matrix (periodic boundary), which is the
standard way to express a DWT as a single orthogonal N x N matrix.
"""

import numpy as np
import matplotlib.pyplot as plt

# db2 (Daubechies-4) orthonormal scaling (low-pass) filter coefficients.
_SQRT3 = np.sqrt(3)
_DB2_LOW = np.array([1 + _SQRT3, 3 + _SQRT3, 3 - _SQRT3, 1 - _SQRT3]) / (4 * np.sqrt(2))
# Quadrature-mirror high-pass (wavelet) filter: g[n] = (-1)^n * h[L-1-n].
_DB2_HIGH = np.array([_DB2_LOW[3], -_DB2_LOW[2], _DB2_LOW[1], -_DB2_LOW[0]])


def db2_wavelet_matrix(n, low_pass=_DB2_LOW, high_pass=_DB2_HIGH):
    """Build the N x N orthogonal one-level db2 DWT matrix (N even, periodic boundary).

    The first N/2 rows are the (circularly shifted, downsampled) low-pass
    filter; the last N/2 rows are the high-pass filter, matching the
    conventional filter-bank layout used for the Haar matrix in item 3.6.
    """
    num_pairs = n // 2
    filter_len = len(low_pass)
    matrix = np.zeros((n, n))

    for i in range(num_pairs):
        for k in range(filter_len):
            col = (2 * i + k) % n
            matrix[i, col] = low_pass[k]
            matrix[num_pairs + i, col] = high_pass[k]

    return matrix


def wavelet_basis_2d(n):
    """Generate the N*N 2D db2 wavelet basis images for an N x N grid."""
    w = db2_wavelet_matrix(n)
    return [np.outer(w[i], w[j]) for i in range(n) for j in range(n)]


def plot_wavelet_basis_2d(n):
    basis_functions = wavelet_basis_2d(n)

    fig, axs = plt.subplots(n, n, figsize=(12, 12))

    min_val = min(np.min(basis) for basis in basis_functions)
    max_val = max(np.max(basis) for basis in basis_functions)

    for idx, ax in enumerate(axs.flat):
        ax.imshow(basis_functions[idx], cmap="gray", vmin=min_val, vmax=max_val, interpolation="none")
        u_freq, v_freq = idx % n, idx // n
        ax.set_title(f"({u_freq},{v_freq})", fontsize=8, pad=2)
        ax.axis("off")

    plt.suptitle(f"2D Daubechies-2 Wavelet Basis Functions ({n}x{n})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_wavelet_basis_2d(n=8)
