"""Item 3.5: 2D Walsh-Hadamard Transform basis functions for an N x N grid (N=8).

The Hadamard matrix is a square +-1 matrix with mutually orthogonal
rows, built by the classic Sylvester recursive construction:

    H(1) = [1]
    H(2N) = [[H(N),  H(N)],
             [H(N), -H(N)]]

Rows of ``H(N)`` in this "natural" construction order are *not* sorted
by sequency (their number of sign changes along the row), which is the
conventional way to display Walsh functions -- so after building the
natural-order matrix, its rows/columns are permuted into sequency
(Walsh) order for display. The 2D basis image at position (i, j) is
the outer product of Hadamard rows i and j, matching how a separable
2D transform's basis is built from a 1D basis in general.
"""

import numpy as np
import matplotlib.pyplot as plt


def hadamard_matrix(n):
    """Recursively construct an N x N Hadamard matrix (N must be a power of 2).

    Args:
        n: Matrix size, must be a power of 2.

    Returns:
        An N x N array of +1/-1 entries with mutually orthogonal rows
        (H @ H.T == N * I).
    """
    if n == 1:
        return np.array([[1]])
    h = hadamard_matrix(n // 2)
    return np.block([[h, h], [h, -h]])


def wht_basis_2d(n):
    """Generate the N^2 2D Walsh-Hadamard basis images (natural Hadamard order).

    Args:
        n: Grid size N.

    Returns:
        A list of N^2 2D arrays: basis[i*N + j] = outer(H[i], H[j]).
    """
    h = hadamard_matrix(n)
    return [np.outer(h[i], h[j]) for i in range(n) for j in range(n)]


def rearrange_basis(basis_functions, n):
    """Reorder the natural-Hadamard-order basis into sequency (Walsh) order.

    Kept as the original explicit index swaps (rather than a generic
    loop) since this reordering is specific to N=8 and was derived
    empirically to match the conventional Walsh sequency ordering --
    each line below swaps one pair of rows or columns in the
    (N, N, N, N) index tensor of basis images.

    Args:
        basis_functions: A length-N^2 sequence of N x N basis images
            in natural Hadamard order, as returned by
            :func:`wht_basis_2d`.
        n: Grid size N.

    Returns:
        A (N^2, N, N) array of the same basis images, reordered by
        sequency.
    """
    basis_functions = np.array(basis_functions).reshape(n, n, n, n)

    # Swap columns
    basis_functions[:, [1, 4], :, :] = basis_functions[:, [4, 1], :, :]
    basis_functions[:, [4, 7], :, :] = basis_functions[:, [7, 4], :, :]
    basis_functions[:, [5, 6], :, :] = basis_functions[:, [6, 5], :, :]
    basis_functions[:, [4, 5], :, :] = basis_functions[:, [5, 4], :, :]
    basis_functions[:, [3, 4], :, :] = basis_functions[:, [4, 3], :, :]
    basis_functions[:, [2, 3], :, :] = basis_functions[:, [3, 2], :, :]

    # Swap rows
    basis_functions[[1, 4], :, :, :] = basis_functions[[4, 1], :, :, :]
    basis_functions[[4, 7], :, :, :] = basis_functions[[7, 4], :, :, :]
    basis_functions[[5, 6], :, :, :] = basis_functions[[6, 5], :, :, :]
    basis_functions[[4, 5], :, :, :] = basis_functions[[5, 4], :, :, :]
    basis_functions[[3, 4], :, :, :] = basis_functions[[4, 3], :, :, :]
    basis_functions[[2, 3], :, :, :] = basis_functions[[3, 2], :, :, :]

    return basis_functions.reshape(n * n, n, n)


def plot_wht_basis_2d(n):
    """Render the full N x N grid of sequency-ordered Walsh-Hadamard basis images.

    Args:
        n: Grid size N; produces an N x N array of subplots.
    """
    basis_functions = wht_basis_2d(n)
    basis_functions = rearrange_basis(basis_functions, n)

    fig, axs = plt.subplots(n, n, figsize=(12, 12))

    min_val = min(np.min(basis) for basis in basis_functions)
    max_val = max(np.max(basis) for basis in basis_functions)

    for idx, ax in enumerate(axs.flat):
        ax.imshow(basis_functions[idx], cmap="gray", vmin=min_val, vmax=max_val, interpolation="none")
        u_freq, v_freq = idx % n, idx // n
        ax.set_title(f"({u_freq},{v_freq})", fontsize=8, pad=2)
        ax.axis("off")

    plt.suptitle(f"2D Walsh-Hadamard Basis Functions ({n}x{n})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_wht_basis_2d(n=8)
