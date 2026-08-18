import numpy as np
import rasterio
import matplotlib.pyplot as plt

# List of Landsat band files (e.g., first 6 bands)
band_filenames = ["B1.TIF", "B2.TIF", "B3.TIF", "B4.TIF", "B5.TIF", "B6.TIF"]

# Read bands and store them in a 3D array (rows, cols, bands)
image_bands = []
for filename in band_filenames:
    print(f"Loading: Data\Landsat-9\{filename}")
    with rasterio.open(f"V1/Data/Landsat-9/{filename}") as src:
        image_bands.append(src.read(1))  # Read each band as a 2D array

# Convert the list of bands to a NumPy array (stacked along the third axis)
image_stack = np.dstack(image_bands)
print("Shape of stacked image:", image_stack.shape)  # Expected: (rows, cols, num_bands)

# Reshape image data to (num_pixels, num_bands)
num_rows, num_cols, num_bands = image_stack.shape
reshaped_image_data = image_stack.reshape(num_rows * num_cols, num_bands)

# Compute mean for each band (column-wise mean)
band_means = np.mean(reshaped_image_data, axis=0)

# Center the data by subtracting the mean (standardization)
centered_data = reshaped_image_data - band_means

# Compute the covariance matrix
covariance_matrix = np.cov(centered_data, rowvar=False)

# Compute eigenvalues and eigenvectors of the covariance matrix
eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

# Sort eigenvalues and corresponding eigenvectors in descending order
sorted_indices = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_indices]
eigenvectors = eigenvectors[:, sorted_indices]

# Select the top 3 principal components
selected_eigenvectors = eigenvectors[:, :]

# Project the data into the new PCA space
pca_transformed_data = np.dot(centered_data, selected_eigenvectors)

# Reshape PCA-transformed data back to original image dimensions
pca_image = -1 * pca_transformed_data.reshape(num_rows, num_cols, 6)

# Display the first principal component
plt.imshow(pca_image[:, :, 0], cmap='gray')
plt.title("Principal Component 1 - PCA Transformation")
plt.colorbar()
plt.show()

# Display the second principal component
plt.imshow(pca_image[:, :, 1], cmap='gray')
plt.title("Principal Component 2 - PCA Transformation")
plt.colorbar()
plt.show()

# Display the third principal component
plt.imshow(pca_image[:, :, 2], cmap='gray')
plt.title("Principal Component 3 - PCA Transformation")
plt.colorbar()
plt.show()

# Display the third principal component
plt.imshow(pca_image[:, :, 3], cmap='gray')
plt.title("Principal Component 3 - PCA Transformation")
plt.colorbar()
plt.show()

# Display the third principal component
plt.imshow(pca_image[:, :, 4], cmap='gray')
plt.title("Principal Component 3 - PCA Transformation")
plt.colorbar()
plt.show()

# Display the third principal component
plt.imshow(pca_image[:, :, 5], cmap='gray')
plt.title("Principal Component 3 - PCA Transformation")
plt.colorbar()
plt.show()

# Compute explained variance ratio for the selected components
explained_variance_ratio = eigenvalues / np.sum(eigenvalues)
print("Explained Variance Ratio for top 3 components:", explained_variance_ratio[:3])
