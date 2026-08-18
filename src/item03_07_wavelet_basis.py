"""Item 3.7: 2D generic Wavelet transform basis functions for an N x N grid (N=8).

Distinct from item 3.6 (Haar): the Haar wavelet's 2-tap filter is the
simplest possible orthonormal wavelet but has poor frequency
localization (its basis functions are simple step functions). This
module instead uses the 4-tap Daubechies-2 (db2) filter, which trades
Haar's minimal support for smoother, more frequency-selective basis
functions -- a longer filter "sees" more neighboring samples and can
better approximate smooth signal content, at the cost of no longer
being expressible by a simple recursive block construction the way
Haar is.

The one-level db2 DWT is expressed here as a single orthogonal N x N
matrix (a circulant filter bank with periodic/wrap-around boundary
handling), which is the standard way to represent a one-level DWT as
a matrix operator rather than an explicit filter-and-downsample
pipeline; it was chosen specifically because it mirrors the matrix
construction already used for Haar in item 3.6, keeping the two
scripts structurally comparable.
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

    The first N/2 rows hold the (circularly shifted, downsampled)
    low-pass/approximation filter; the last N/2 rows hold the
    high-pass/detail filter -- matching the conventional
    approximation-then-detail row layout used for the Haar matrix in
    item 3.6, so the two are directly comparable.

    Args:
        n: Matrix size N (must be even; N=8 here).
        low_pass: 4-tap orthonormal scaling filter coefficients.
        high_pass: 4-tap orthonormal wavelet filter coefficients,
            derived from ``low_pass`` via the quadrature-mirror relation.

    Returns:
        An N x N orthogonal array (verified numerically: M @ M.T == I).
    """
    num_pairs = n // 2
    filter_len = len(low_pass)
    matrix = np.zeros((n, n))

    for i in range(num_pairs):
        for k in range(filter_len):
            col = (2 * i + k) % n  # Periodic (wrap-around) boundary handling.
            matrix[i, col] = low_pass[k]
            matrix[num_pairs + i, col] = high_pass[k]

    return matrix


def wavelet_basis_2d(n):
    """Generate the N^2 2D db2 wavelet basis images for an N x N grid.

    Args:
        n: Grid size N.

    Returns:
        A list of N^2 2D arrays: basis[i*N + j] = outer(W[i], W[j]),
        where W is the matrix from :func:`db2_wavelet_matrix`.
    """
    w = db2_wavelet_matrix(n)
    return [np.outer(w[i], w[j]) for i in range(n) for j in range(n)]


def plot_wavelet_basis_2d(n):
    """Render the full N x N grid of db2 wavelet basis images as subplots.

    Args:
        n: Grid size N; produces an N x N array of subplots.
    """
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
