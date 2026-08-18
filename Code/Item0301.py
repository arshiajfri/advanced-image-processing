import numpy as np
import matplotlib.pyplot as plt

def generate_2d_fourier_basis(grid_size):
    """Generate 2D Fourier basis functions for a square grid.
    
    Args:
        grid_size (int): Size of the N x N grid
        
    Returns:
        list: List of 2D numpy arrays representing basis functions
    """
    # Create spatial coordinates (0 to grid_size-1 in both dimensions)
    spatial_indices = np.arange(grid_size)
    x_coords, y_coords = np.meshgrid(spatial_indices, spatial_indices)
    
    basis_images = []
    
    # Generate basis functions for all wavenumber combinations
    for vertical_wavenumber in range(grid_size):
        for horizontal_wavenumber in range(grid_size):
            # Create 2D cosine basis function with current wavenumbers
            basis_image = np.cos(2 * np.pi * (
                horizontal_wavenumber * x_coords / grid_size +
                vertical_wavenumber * y_coords / grid_size
            ))
            basis_images.append(basis_image)
    
    return basis_images

def visualize_fourier_basis(grid_size):
    """Plot 2D Fourier basis functions in a grid layout.
    
    Args:
        grid_size (int): Size of the basis function grid (N x N)
    """
    basis_images = generate_2d_fourier_basis(grid_size)
    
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
        
        # Add wavenumber labels instead of index
        kx = idx % grid_size
        ky = idx // grid_size
        ax.set_title(f"({kx},{ky})", fontsize=8, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.suptitle(f"2D Fourier Basis Functions ({grid_size}x{grid_size})", 
               fontsize=14, fontweight='bold')
    plt.show()

if __name__ == "__main__":
    # Example usage with 8x8 grid
    VISUALIZATION_GRID_SIZE = 8
    visualize_fourier_basis(VISUALIZATION_GRID_SIZE)