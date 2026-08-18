import numpy as np
import rasterio
import matplotlib.pyplot as plt

def read_raster_band(image_path):
    with rasterio.open(image_path) as dataset:
        band = dataset.read(1)  # Read the first band (grayscale)
    return band

def compute_fft2(image):
    return np.fft.fft2(image)

def create_gaussian_lowpass_mask(shape, sigma=30):
    rows, cols = shape
    cr, cc = rows // 2, cols // 2  # Center coordinates
    x = np.linspace(-cc, cc, cols)
    y = np.linspace(-cr, cr, rows)
    X, Y = np.meshgrid(x, y)
    gaussian_mask = np.exp(-(X**2 + Y**2) / (2 * sigma**2))
    return gaussian_mask

def apply_gaussian_lowpass(fft_result, sigma=30):
    fft_shifted = np.fft.fftshift(fft_result)  # Shift zero frequency to center
    filter_mask = create_gaussian_lowpass_mask(fft_result.shape, sigma)
    filtered_fft = fft_shifted * filter_mask  # Apply Gaussian filter
    return np.fft.ifftshift(filtered_fft)  # Unshift before inverse transform

def compute_ifft2(filtered_fft):
    return np.abs(np.fft.ifft2(filtered_fft))

def quicksort(arr):
    if len(arr) <= 1:
        return arr
    else:
        pivot = arr[len(arr) // 2]
        left = [x for x in arr if x < pivot]
        middle = [x for x in arr if x == pivot]
        right = [x for x in arr if x > pivot]
        return quicksort(left) + middle + quicksort(right)

def process_image(image_path):
    # Read image
    image = read_raster_band(image_path)
    
    # Compute FFT
    fft_result = compute_fft2(image)
    original_spectrum = np.log1p(np.abs(np.fft.fftshift(fft_result)))
    
    # Apply Gaussian low-pass filter
    filtered_fft = apply_gaussian_lowpass(fft_result, sigma=60)
    filtered_spectrum = np.log1p(np.abs(np.fft.fftshift(filtered_fft)))
    
    sorted_spectrum = quicksort(list(original_spectrum.flatten()))
    print("Quick Sort: ", sorted_spectrum[:10])
    # Compute inverse FFT
    filtered_image = compute_ifft2(filtered_fft)
    
    # Display results
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(original_spectrum, cmap='gray')
    axes[0, 1].set_title("Original Frequency Spectrum")
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(filtered_spectrum, cmap='gray')
    axes[1, 0].set_title("Filtered Frequency Spectrum")
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(filtered_image, cmap='gray', vmin=np.min(image), vmax=np.max(image))
    axes[1, 1].set_title("Filtered Image (Gaussian Low-Pass)")
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Define the image path
    image_path = "V2/Data/Landsat-9/B5.TIF"

    # Run the processing function
    process_image(image_path)