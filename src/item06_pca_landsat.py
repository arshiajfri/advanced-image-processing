"""Item 6: Principal Component Analysis on Landsat-9 bands 1-6.

Stacks bands 1-6 of the Landsat-9 scene, computes the inter-band
covariance matrix, and projects every pixel's 6-band spectral vector
onto that matrix's eigenvectors -- the classic covariance-based PCA
formulation. The resulting six principal-component images (PC1-PC6)
are mutually uncorrelated linear combinations of the original bands,
ranked by how much of the scene's total spectral variance each one
explains (PC1 the most, PC6 typically the least, often dominated by
sensor noise). This is exactly the dimensionality-reduction /
band-decorrelation step widely used in remote sensing to compress
multi-band imagery before further analysis or visualization.
"""

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from common.paths import data_path

BAND_FILENAMES = ["B1.TIF", "B2.TIF", "B3.TIF", "B4.TIF", "B5.TIF", "B6.TIF"]


def load_band_stack(band_filenames=BAND_FILENAMES):
    """Read each band and stack them into a (rows, cols, bands) array.

    Args:
        band_filenames: Landsat-9 band filenames, resolved under
            ``Data/Landsat-9/``, in the order they should occupy the
            output stack's band axis.

    Returns:
        A 3D array of shape (rows, cols, len(band_filenames)).
    """
    bands = []
    for filename in band_filenames:
        path = data_path("Landsat-9", filename)
        print(f"Loading: {path}")
        with rasterio.open(path) as src:
            bands.append(src.read(1))
    return np.dstack(bands)


def compute_pca(image_stack):
    """Run PCA on a (rows, cols, bands) stack via covariance eigendecomposition.

    Every pixel's spectral vector (its value across all bands) is
    treated as one observation; the pipeline is: center each band to
    zero mean, form the band-by-band covariance matrix, eigendecompose
    it, then project every pixel's centered spectral vector onto the
    eigenvectors (sorted by descending eigenvalue) to obtain its
    principal-component values.

    Args:
        image_stack: A (rows, cols, bands) array as produced by
            :func:`load_band_stack`.

    Returns:
        A 2-tuple ``(pca_image, eigenvalues)``: the (rows, cols, bands)
        principal-component image (band 0 = PC1, the highest-variance
        component), and the eigenvalues themselves in descending order
        (each proportional to the variance its component explains).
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
    """Display each principal component and print its explained-variance ratio.

    Args:
        pca_image, eigenvalues: As returned by :func:`compute_pca`.
    """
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
    """Load the 6-band stack, run PCA, and display all six components."""
    image_stack = load_band_stack()
    print("Shape of stacked image:", image_stack.shape)

    pca_image, eigenvalues = compute_pca(image_stack)
    plot_components(pca_image, eigenvalues)


if __name__ == "__main__":
    main()
