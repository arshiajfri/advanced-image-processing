"""Item 3.5: 2D Walsh-Hadamard Transform basis functions for an N x N grid (N=8).

The natural-order Hadamard matrix is generated recursively, then rows
and columns are reordered by sequency (number of sign changes) so the
basis images are displayed in the conventional Walsh order.
"""

import numpy as np
import matplotlib.pyplot as plt


def hadamard_matrix(n):
    """Generate an N x N Hadamard matrix recursively (N must be a power of 2)."""
    if n == 1:
        return np.array([[1]])
    h = hadamard_matrix(n // 2)
    return np.block([[h, h], [h, -h]])


def wht_basis_2d(n):
    """Generate the N*N 2D Walsh-Hadamard basis images (natural Hadamard order)."""
    h = hadamard_matrix(n)
    return [np.outer(h[i], h[j]) for i in range(n) for j in range(n)]


def rearrange_basis(basis_functions, n):
    """Reorder the natural-Hadamard-order basis into sequency (Walsh) order.

    Kept as the original explicit index swaps (rather than a generic
    loop) since this reordering is specific to N=8 and was derived
    empirically to match the conventional Walsh sequency ordering.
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
