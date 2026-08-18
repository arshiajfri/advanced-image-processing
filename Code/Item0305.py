"""
2D Walsh-Hadamard Transform (WHT) Basis Visualization
Author: [Your Name]
Date: [Date]
License: [MIT/BSD/etc.]

This script generates and visualizes the 2D Walsh-Hadamard Transform (WHT) 
basis functions for an N x N grid using the Hadamard matrix.
"""

import numpy as np
import matplotlib.pyplot as plt

def hadamard_matrix(N):
    """Generate an N x N Hadamard matrix recursively (N must be a power of 2)."""
    if N == 1:
        return np.array([[1]])
    
    H = hadamard_matrix(N // 2)
    return np.block([[H, H], [H, -H]])

def wht_basis_2d(N):
    """Generate 2D Walsh-Hadamard Transform (WHT) basis functions using Hadamard matrix."""
    H = hadamard_matrix(N)
    basis_functions = [np.outer(H[i], H[j]) for i in range(N) for j in range(N)]
    return basis_functions

def rearrange_basis(basis_functions, N):
    """Rearrange basis functions as per user-specified modifications."""
    basis_functions = np.array(basis_functions).reshape(N, N, N, N)
    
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
    
    return basis_functions.reshape(N*N, N, N)

def plot_wht_basis_2d(N):
    """Plot 2D Walsh-Hadamard Transform (WHT) basis functions after rearrangement."""
    basis_functions = wht_basis_2d(N)
    basis_functions = rearrange_basis(basis_functions, N)
    
    # Create figure with N x N subplots
    fig, axs = plt.subplots(N, N, figsize=(12, 12))
    
    # Find global min/max for consistent colormap scaling
    min_val = min(np.min(basis) for basis in basis_functions)
    max_val = max(np.max(basis) for basis in basis_functions)
    
    for idx, ax in enumerate(axs.flat):
        ax.imshow(basis_functions[idx], cmap='gray', vmin=min_val, vmax=max_val, interpolation='none')
        u_freq = idx % N
        v_freq = idx // N
        ax.set_title(f"({u_freq},{v_freq})", fontsize=8, pad=2)
        ax.axis('off')
    
    plt.suptitle(f"2D Walsh-Hadamard Basis Functions ({N}x{N})", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    GRID_SIZE = 8
    plot_wht_basis_2d(GRID_SIZE)
