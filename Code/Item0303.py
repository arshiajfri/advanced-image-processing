"""
2D Discrete Cosine Transform (DCT) Basis Visualization
Author: [Your Name]
Date: [Date]
License: [MIT/BSD/etc.]

This script generates and visualizes the 2D Discrete Cosine Transform (DCT) 
basis functions for an N x N grid.
"""

import numpy as np
import matplotlib.pyplot as plt

def generate_2d_dct_basis(grid_size):
    """Generate 2D Discrete Cosine Transform (DCT) basis functions.
    
    Args:
        grid_size (int): Size of the N x N grid
    
    Returns:
        list: List of 2D numpy arrays representing DCT basis functions
    """
    # Create spatial coordinates (0 to grid_size-1 in both dimensions)
    spatial_indices = np.arange(grid_size)
    x_coords, y_coords = np.meshgrid(spatial_indices, spatial_indices)
    
    basis_images = []
    
    # Normalization function for DCT
    def alpha(k):
        return np.sqrt(1.0/grid_size) if k == 0 else np.sqrt(2.0/grid_size)
    
    # Generate basis functions for all frequency combinations
    for v_freq in range(grid_size):
        for u_freq in range(grid_size):
            basis_image = (alpha(u_freq) * alpha(v_freq) *
                           np.cos((2 * x_coords + 1) * u_freq * np.pi / (2 * grid_size)) *
                           np.cos((2 * y_coords + 1) * v_freq * np.pi / (2 * grid_size)))
            basis_images.append(basis_image)
    
    return basis_images

def visualize_dct_basis(grid_size):
    """Plot 2D DCT basis functions in a grid layout.
    
    Args:
        grid_size (int): Size of the basis function grid (N x N)
    """
    basis_images = generate_2d_dct_basis(grid_size)
    
    # Create figure with N x N subplots
    fig, axes = plt.subplots(grid_size, grid_size, 
                           figsize=(12, 12),
                           tight_layout=True)
    
    # Find global min/max for consistent colormap scaling
    min_intensity = min(img.min() for img in basis_images)
    max_intensity = max(img.max() for img in basis_images)
    
    # Plot each basis function
    for idx, ax in enumerate(axes.flat):
        ax.imshow(basis_images[idx], 
                cmap='gray',
                vmin=min_intensity, 
                vmax=max_intensity,
                interpolation='nearest')
        
        # Add frequency labels instead of index
        u_freq = idx % grid_size
        v_freq = idx // grid_size
        ax.set_title(f"({u_freq},{v_freq})", fontsize=8, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.suptitle(f"2D DCT Basis Functions ({grid_size}x{grid_size})", 
               fontsize=14, fontweight='bold')
    plt.show()

if __name__ == "__main__":
    # Example usage with 8x8 grid
    GRID_SIZE = 8
    visualize_dct_basis(GRID_SIZE)
