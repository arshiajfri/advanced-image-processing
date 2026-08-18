"""Item 6: PCA on Landsat-9 bands 1-6.

Stacks bands 1-6 of the Landsat-9 scene, computes the band covariance
matrix, and projects the data onto its eigenvectors to produce the six
principal components PC1-PC6 (PC1 carries the most variance).
"""

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from common.paths import data_path

BAND_FILENAMES = ["B1.TIF", "B2.TIF", "B3.TIF", "B4.TIF", "B5.TIF", "B6.TIF"]


def load_band_stack(band_filenames=BAND_FILENAMES):
    """Read each band and stack them into a (rows, cols, bands) array."""
    bands = []
    for filename in band_filenames:
        path = data_path("Landsat-9", filename)
        print(f"Loading: {path}")
        with rasterio.open(path) as src:
            bands.append(src.read(1))
    return np.dstack(bands)


def compute_pca(image_stack):
    """Run PCA on a (rows, cols, bands) stack via covariance eigendecomposition.

    Returns the principal-component image (rows, cols, bands) and the
    eigenvalues sorted in descending order of explained variance.
    """
    num_rows, num_cols, num_bands = image_stack.shape
    pixels = image_stack.reshape(num_rows * num_cols, num_bands).astype(np.float64)

    band_means = np.mean(pixels, axis=0)
    centered = pixels - band_means

    covariance_matrix = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

    # np.linalg.eigh returns ascending order; flip to descending (PC1 first).
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    transformed = centered @ eigenvectors
    # Eigenvector sign is arbitrary; the original script negated the
    # projection so brighter pixels indicate positive loading. Kept
    # for visual continuity with prior runs.
    pca_image = -1 * transformed.reshape(num_rows, num_cols, num_bands)

    return pca_image, eigenvalues


def plot_components(pca_image, eigenvalues):
    explained_variance_ratio = eigenvalues / np.sum(eigenvalues)
    num_bands = pca_image.shape[2]

    for i in range(num_bands):
        plt.imshow(pca_image[:, :, i], cmap="gray")
        plt.title(f"Principal Component {i + 1} - PCA Transformation")
        plt.colorbar()
        plt.show()

    print("Explained variance ratio (PC1-PC{}):".format(num_bands),
          explained_variance_ratio)


def main():
    image_stack = load_band_stack()
    print("Shape of stacked image:", image_stack.shape)

    pca_image, eigenvalues = compute_pca(image_stack)
    plot_components(pca_image, eigenvalues)


if __name__ == "__main__":
    main()
