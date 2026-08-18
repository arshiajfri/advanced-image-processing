"""
2D Haar Wavelet Transform (Haar) Basis Visualization
Author: [Your Name]
Date: [Date]
License: [MIT/BSD/etc.]

This script generates and visualizes the 2D Haar Wavelet Transform (Haar) 
basis functions for an N x N grid using the Haar matrix.
"""

import numpy as np
import matplotlib.pyplot as plt

def haar_matrix(N):
    """Generate an N x N Haar wavelet matrix recursively (N must be a power of 2)."""
    if N == 2:
        return np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    
    H = haar_matrix(N // 2)
    I = np.eye(N // 2)
    
    upper = np.kron(H, [1, 1]) / np.sqrt(2)
    lower = np.kron(I, [1, -1]) / np.sqrt(2)
    
    return np.vstack((upper, lower))

def haar_basis_2d(N):
    """Generate 2D Haar Wavelet Transform (Haar) basis functions using Haar matrix."""
    H = haar_matrix(N)
    basis_functions = [np.outer(H[i], H[j]) for i in range(N) for j in range(N)]
    return basis_functions

def plot_haar_basis_2d(N):
    """Plot 2D Haar Wavelet Transform (Haar) basis functions."""
    basis_functions = haar_basis_2d(N)
    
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
    
    plt.suptitle(f"2D Haar Wavelet Basis Functions ({N}x{N})", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    GRID_SIZE = 8
    plot_haar_basis_2d(GRID_SIZE)
