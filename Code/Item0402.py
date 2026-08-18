import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import rasterio

image_data = cv2.imread("V2\Data\Imag_03_Spot.jpg")
plt.imshow(image_data, cmap='gray')

colorbar = plt.colorbar(orientation="vertical")
colorbar.set_label("Pixel Intensity", fontsize=14, weight='bold')

plt.title("Spot Image", fontsize=15, color="black", weight='bold')
plt.axis('off')
plt.show()

# Plot histogram with improved aesthetics
plt.hist(image_data.ravel(), bins=256, range=[0, 256], color='purple', edgecolor='black', alpha=0.7)
plt.title('Grayscale Image Histogram', fontsize=16, fontweight='bold', color='black')
plt.xlabel('Pixel Intensity', fontsize=14, color='darkslategray')
plt.ylabel('Frequency', fontsize=14, color='darkslategray')

# Add grid and remove top/right borders for a cleaner look
plt.grid()

plt.show()

points = pd.read_csv("V2\Data\Image_03_Spot_Coordinates.txt",
                     header=None,
                     delim_whitespace=True,
                     names=["No", "x", "y", "X", "Y", "Z"])
points = points.sort_values("No")

plt.imshow(image_data, cmap='gray')

# Adding colorbar with improved orientation and aspect ratio
colorbar = plt.colorbar(orientation="vertical")
colorbar.set_label("Pixel Intensity", fontsize=14, weight='bold')

# Plot points with label
plt.scatter(points.iloc[:, 1], points.iloc[:, 2], c="yellow", marker="X", s=150, label="Points", edgecolor="black", linewidths=2)

# Annotate each point
for i in range(points.shape[0]):
    x_coord = points.iloc[i, 1]
    y_coord = points.iloc[i, 2]
    plt.text(x_coord + 80, y_coord - 10, str(points.iloc[i, 0]), fontsize=12, color="red", weight='bold', 
             bbox=dict(facecolor='white', edgecolor='red', boxstyle='round,pad=0.3', alpha=0.5))
    
# Adding a title, legend, and colorbar for reference
plt.title("Spot Image with Ground Control Points (GCPs)", fontsize=15, color="black", weight='bold')

# Display legend
plt.legend(loc="upper right", fontsize=12)

plt.axis('off')  # Hide axis for a cleaner look
plt.show()

# Define the list of indices for ICP points
ICP_indices = [7, 10, 12, 15, 16, 20, 22, 24]

# Extract coordinates for ICP (Independent Check Points) and GCP (Ground Control Points)
ICP_points = points[points["No"].isin(ICP_indices)]
GCP_points = points[~points["No"].isin(ICP_indices)]

plt.imshow(image_data, cmap='gray')

# Adding colorbar with improved orientation and aspect ratio
colorbar = plt.colorbar(orientation="vertical")
colorbar.set_label("Pixel Intensity", fontsize=14, weight='bold')

# Plot ICP points with label
plt.scatter(ICP_points.iloc[:, 1], ICP_points.iloc[:, 2], c="green", marker="X", s=150, label="ICP", edgecolor="black", linewidths=2)
# Plot GCP points with label
plt.scatter(GCP_points.iloc[:, 1], GCP_points.iloc[:, 2], c="yellow", marker="o", s=150, label="GCP", edgecolor="black", linewidths=2)

# Annotate each point
for i in range(points.shape[0]):
    x_coord = points.iloc[i, 1]
    y_coord = points.iloc[i, 2]
    plt.text(x_coord + 80, y_coord - 10, str(points.iloc[i, 0]), fontsize=12, color="red", weight='bold', 
             bbox=dict(facecolor='white', edgecolor='red', boxstyle='round,pad=0.3', alpha=0.5))

# Adding a title, legend, and colorbar for reference
plt.title("Spot Image with Ground Control Points (GCPs) and Independent Contol Points(ICPs)", fontsize=15, color="black", weight='bold')

# Display legend
plt.legend(loc="upper right", fontsize=12)

plt.axis('off')  # Hide axis for a cleaner look
plt.show()

def calculate_RMSE(observed_x, observed_y, calculated_x, calculated_y):
    # Calculate residuals in x and y directions
    dr_x = calculated_x - observed_x
    dr_y = calculated_y - observed_y

    # Calculate Euclidean distance for each residual
    residuals = np.sqrt(dr_x ** 2 + dr_y ** 2)
    
    # Calculate RMSE
    rmse = np.sqrt(np.sum(residuals ** 2) / (len(residuals) - 1))
    
    return rmse, dr_x, dr_y

def affine_backward(x_GCP, y_GCP, X_GCP, Y_GCP, X_coord, Y_coord):
    n = x_GCP.shape[0]
    L = np.concatenate((X_GCP, Y_GCP))

    A = np.zeros((2*n, 6))
    for i in range(2*n):
        if i < n:
            A[i, :] = [x_GCP[i], y_GCP[i], 1, 0, 0, 0]
        else:
            j = i - n
            A[i, :] = [0, 0, 0, x_GCP[j], y_GCP[j], 1]

    X = np.dot(np.linalg.inv(np.dot(A.T, A)), np.dot(A.T, L))

    a1, a2, a3, b1, b2, b3 = X
    
    x_coord_calc = a1 * X_coord + a2 * Y_coord + a3
    y_coord_calc = b1 * X_coord + b2 * Y_coord + b3

    return x_coord_calc, y_coord_calc

def plot_dr_vectors(img, ICP_points, GCP_points, points, dr_x, dr_y, scale_factor=1):
    plt.imshow(img, cmap='gray')

    # Adding colorbar with improved orientation and aspect ratio
    colorbar = plt.colorbar(orientation="vertical")
    colorbar.set_label("Pixel Intensity", fontsize=14, weight='bold')

    # Plot ICP points with label
    plt.scatter(ICP_points.iloc[:, 1], ICP_points.iloc[:, 2], c="green", marker="X", s=150, label="ICP", edgecolor="black", linewidths=2)
    # Plot GCP points with label
    plt.scatter(GCP_points.iloc[:, 1], GCP_points.iloc[:, 2], c="yellow", marker="o", s=150, label="GCP", edgecolor="black", linewidths=2)

    # Annotate each point
    for i in range(points.shape[0]):
        x_coord = points.iloc[i, 1]
        y_coord = points.iloc[i, 2]
        plt.text(x_coord + 80, y_coord - 10, str(points.iloc[i, 0]), fontsize=12, color="red", weight='bold', 
                bbox=dict(facecolor='white', edgecolor='red', boxstyle='round,pad=0.3', alpha=0.5))

    # Adding a title, legend, and colorbar for reference
    plt.title("Spot Image with Ground Control Points (GCPs), Independent Contol Points(ICPs) and Residual Vectors (Calculated - Actual ICP)", fontsize=15, color="black", weight='bold')

    # Display legend
    plt.legend(loc="upper right", fontsize=12)

    plt.quiver(ICP_points.iloc[:, 1], ICP_points.iloc[:, 2], dr_x * scale_factor, dr_y * scale_factor, angles='xy', scale_units='xy', scale=1, color='r')
    plt.xlabel("X (ICP)")
    plt.ylabel("Y (ICP)")
    plt.grid()
    plt.axis('off')
    plt.show()

x_GCP = GCP_points['x'].to_numpy()
y_GCP = GCP_points['y'].to_numpy()
X_GCP = GCP_points['X'].to_numpy()
Y_GCP = GCP_points['Y'].to_numpy()
Z_GCP = GCP_points['Z'].to_numpy()

x_ICP = ICP_points['x'].to_numpy()
y_ICP = ICP_points['y'].to_numpy()
X_ICP = ICP_points['X'].to_numpy()
Y_ICP = ICP_points['Y'].to_numpy()
Z_ICP = ICP_points['Z'].to_numpy()


x_corners = np.array([0, 0, image_data.shape[0], image_data.shape[0]])
y_corners = np.array([0, image_data.shape[1], image_data.shape[1], 0])

X_corners, Y_corners = affine_backward(x_GCP, y_GCP, X_GCP, Y_GCP, x_corners, y_corners)
X_corners = np.round(X_corners)
Y_corners = np.round(Y_corners)

# Generate column and row indices for grid
X_indices = np.arange(X_corners.min() - 10, X_corners.max() + 10, 10)
Y_indices = np.arange(Y_corners.min() - 10, Y_corners.max() + 10, 10)

# Close the rectangle by adding the first point at the end
rectangle_x = np.append(X_corners, X_corners[0])
rectangle_y = np.append(Y_corners, Y_corners[0])

# Plot the rectangle
plt.plot(rectangle_x, rectangle_y, 'b-')  # Blue line for the rectangle
plt.scatter(rectangle_x[:-1], rectangle_y[:-1], color='red')  # Red points for the corners
plt.plot([X_indices.min(),X_indices.min(),X_indices.max(),X_indices.max(),X_indices.min()],[Y_indices.min(),Y_indices.max(),Y_indices.max(),Y_indices.min(),Y_indices.min()],'b-')

# Set labels and title
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Rectangle from Corner Points with 10-Meter Grid')

# Use meshgrid to create all coordinate pairs
X_Ground, Y_Ground = np.meshgrid(X_indices, Y_indices)

# Flatten the arrays if you need them in 1D
X_Ground = X_Ground.ravel()
Y_Ground = Y_Ground.ravel()

with rasterio.open("V2\Data\DEM.tif") as dem:
    dem_data = dem.read(1)
    transform = dem.transform
    rows, cols = ~transform * (X_Ground, Y_Ground)


plt.imshow(dem_data, cmap='gray')

colorbar = plt.colorbar(orientation="vertical")
colorbar.set_label("Pixel Intensity", fontsize=14, weight='bold')

plt.title("DEM", fontsize=15, color="black", weight='bold')
plt.axis('off')
plt.show()

# Vectorized bilinear interpolation function
def bilinear_interpolation_vectorized(image_data, x_img, y_img):
    image_data = np.vstack([image_data, image_data[-1:, :]])
    image_data = np.hstack([image_data, image_data[:, -1:]])

    x_int = np.floor(x_img).astype(int)
    y_int = np.floor(y_img).astype(int)

    # Fractional parts
    x_frac = x_img - x_int
    y_frac = y_img - y_int

    # Gather four neighboring pixel values for all points in a vectorized manner
    L00 = image_data[x_int, y_int]
    L10 = image_data[x_int + 1, y_int]
    L01 = image_data[x_int, y_int + 1]
    L11 = image_data[x_int + 1, y_int + 1]

    # Calculate interpolated values using bilinear interpolation formula
    DN = (L00 * (1 - x_frac) * (1 - y_frac) +
          L10 * x_frac * (1 - y_frac) +
          L01 * (1 - x_frac) * y_frac +
          L11 * x_frac * y_frac)

    return np.round(DN).astype(int)


Z_Ground = bilinear_interpolation_vectorized(dem_data, cols, rows)

def affine3D(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_coord, Y_coord, Z_coord):
    n = x_GCP.shape[0]
    L = np.concatenate((x_GCP, y_GCP))
    
    A = np.zeros((2*n, 8))
    for i in range(2*n):
        if i < n:
            A[i, :] = [X_GCP[i], Y_GCP[i], Z_GCP[i], 1, 0, 0, 0, 0]
        else:
            j = i - n
            A[i, :] = [0, 0, 0, 0, X_GCP[j], Y_GCP[j], Z_GCP[j], 1]

    X = np.dot(np.linalg.inv(np.dot(A.T, A)), np.dot(A.T, L))
    
    a1, a2, a3, a4, b1, b2, b3, b4 = X
    
    x_coord_calc = a1 * X_coord + a2 * Y_coord + a3 * Z_coord + a4
    y_coord_calc = b1 * X_coord + b2 * Y_coord + b3 * Z_coord + b4

    return x_coord_calc, y_coord_calc


x_ICP_affine, y_ICP_affine = affine3D(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_ICP, Y_ICP, Z_ICP)
x_GCP_affine, y_GCP_affine = affine3D(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_GCP, Y_GCP, Z_GCP)

RMSE_affine, dr_x_affine, dr_y_affine = calculate_RMSE(x_ICP, y_ICP, x_ICP_affine, y_ICP_affine)
RMSE_GCP_affine, dr_x_affine_GCP, dr_y_affine_GCP = calculate_RMSE(x_GCP, y_GCP, x_GCP_affine, y_GCP_affine)

# plot_dr_vectors(image_data, ICP_points, GCP_points, points, dr_x_affine, dr_y_affine, scale_factor=20)

print("Affine GCP RMSE:", RMSE_GCP_affine)
print("Affine ICP RMSE:", RMSE_affine)

def polynomial3DD2(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_coord, Y_coord, Z_coord):
    n = x_GCP.shape[0]
    L = np.concatenate((x_GCP, y_GCP))

    A = np.zeros((2*n, 20))
    for i in range(2*n):
        if i < n:
            A[i, :] = [1, X_GCP[i], Y_GCP[i], Z_GCP[i], X_GCP[i]**2, Y_GCP[i]**2, Z_GCP[i]**2, X_GCP[i]*Y_GCP[i], X_GCP[i]*Z_GCP[i], Y_GCP[i]*Z_GCP[i]] + [0] * 10
        else:
            j = i - n
            A[i, :] = [0] * 10 + [1, X_GCP[j], Y_GCP[j], Z_GCP[j], X_GCP[j]**2, Y_GCP[j]**2, Z_GCP[j]**2, X_GCP[j]*Y_GCP[j], X_GCP[j]*Z_GCP[j], Y_GCP[j]*Z_GCP[j]]

    N = np.dot(np.transpose(A), A)
    S = np.dot(np.transpose(A), L)

    X = np.dot(np.linalg.inv(N), S)
    
    a00, a10, a01, a001, a20, a02, a002, a11, a101, a011, b00, b10, b01, b001, b20, b02, b002, b11, b101, b011 = X

    x_coord_calc = a00 + a10 * X_coord + a01 * Y_coord + a001 * Z_coord + a20 * (X_coord**2) + a02 * (Y_coord**2) + a002 * (Z_coord**2) + a11 * (X_coord * Y_coord) + a101 * (X_coord * Z_coord) + a011 * (Y_coord * Z_coord)
    y_coord_calc = b00 + b10 * X_coord + b01 * Y_coord + b001 * Z_coord + b20 * (X_coord**2) + b02 * (Y_coord**2) + b002 * (Z_coord**2) + b11 * (X_coord * Y_coord) + b101 * (X_coord * Z_coord) + b011 * (Y_coord * Z_coord)

    return x_coord_calc, y_coord_calc

x_ICP_polynomialD2, y_ICP_polynomialD2 = polynomial3DD2(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_ICP, Y_ICP, Z_ICP)
x_GCP_polynomialD2, y_GCP_polynomialD2 = polynomial3DD2(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_GCP, Y_GCP, Z_GCP)

RMSE_polynomialD2, dr_x_polynomialD2, dr_y_polynomialD2 = calculate_RMSE(x_ICP, y_ICP, x_ICP_polynomialD2, y_ICP_polynomialD2)
RMSE_GCP_polynomialD2, dr_x_polynomialD2_GCP, dr_y_polynomialD2_GCP = calculate_RMSE(x_GCP, y_GCP, x_GCP_polynomialD2, y_GCP_polynomialD2)

# plot_dr_vectors(image_data, ICP_points, GCP_points, points, dr_x_polynomialD2, dr_y_polynomialD2, scale_factor=200)

print("Polynomial Degree 2 GCP RMSE:", RMSE_GCP_polynomialD2)
print("Polynomial Degree 2 ICP RMSE:", RMSE_polynomialD2)


def DLT(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_coord, Y_coord, Z_coord):
    n = x_GCP.shape[0]
    L = np.concatenate((x_GCP, y_GCP))

    A = np.zeros((2*n, 11))
    for i in range(2*n):
        if i < n:
            A[i, :] = [X_GCP[i], Y_GCP[i], Z_GCP[i], 1, 0, 0, 0, 0, -x_GCP[i]*X_GCP[i], -x_GCP[i]*Y_GCP[i], -x_GCP[i]*Z_GCP[i]]
        else:
            j = i - n
            A[i, :] = [0, 0, 0, 0, X_GCP[j], Y_GCP[j], Z_GCP[j], 1, -y_GCP[j]*X_GCP[j], -y_GCP[j]*Y_GCP[j], -y_GCP[j]*Z_GCP[j]]

    X = np.dot(np.linalg.inv(np.dot(A.T, A)), np.dot(A.T, L))

    a1, a2, a3, a4, b1, b2, b3, b4, c1, c2, c3 = X
    
    x_coord_calc = (a1*X_coord + a2*Y_coord + a3*Z_coord+a4)/(c1*X_coord+c2*Y_coord+c3*Z_coord+1)
    y_coord_calc = (b1*X_coord + b2*Y_coord + b3*Z_coord+b4)/(c1*X_coord+c2*Y_coord+c3*Z_coord+1)

    return x_coord_calc, y_coord_calc

x_ICP_DLT, y_ICP_DLT = DLT(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_ICP, Y_ICP, Z_ICP)
x_GCP_DLT, y_GCP_DLT = DLT(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_GCP, Y_GCP, Z_GCP)

RMSE_DLT, dr_x_DLT, dr_y_DLT = calculate_RMSE(x_ICP, y_ICP, x_ICP_DLT, y_ICP_DLT)
RMSE_GCP_DLT, dr_x_DLT_GCP, dr_y_DLT_GCP = calculate_RMSE(x_GCP, y_GCP, x_GCP_DLT, y_GCP_DLT)

# plot_dr_vectors(image_data, ICP_points, GCP_points, points, dr_x_DLT, dr_y_DLT, scale_factor=30)

print("Projective GCP RMSE:", RMSE_GCP_DLT)
print("Projective ICP RMSE:", RMSE_DLT)


# RMSE values for different methods (replace these values with your actual data)
icp_rmse = [RMSE_affine, RMSE_DLT, RMSE_polynomialD2]  # ICP: Affine, DLT, etc.
gcp_rmse = [RMSE_GCP_affine, RMSE_GCP_DLT, RMSE_GCP_polynomialD2]  # GCP: Affine, DLT, etc.

# Model labels (methods)
models = ['Affine 3D', 'DLT', 'GlobalPolynomial 3D']  # Replace with your model names

# X-axis positions for each group
x = np.arange(len(models))

# Bar width
bar_width = 0.35

# Create the plot
fig, ax = plt.subplots()

# Plot ICP RMSE bars
rects1 = ax.bar(x - bar_width / 2, icp_rmse, bar_width, label='ICP', color='skyblue', edgecolor='black', linewidth=1)

# Plot GCP RMSE bars
rects2 = ax.bar(x + bar_width / 2, gcp_rmse, bar_width, label='GCP', color='salmon', edgecolor='black', linewidth=1)

# Add labels, title, and legend
ax.set_xlabel('Methods', fontsize=12)
ax.set_ylabel('RMSE', fontsize=12)
ax.set_title('RMSE Comparison for ICP and GCP Across Methods', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11)
ax.legend(fontsize=11)

# Connect GCP bars with lines
for i in range(len(models) - 1):
    x1_gcp = x[i] + bar_width / 2  # GCP bar position (current)
    x2_gcp = x[i + 1] + bar_width / 2  # GCP bar position (next model)
    y1_gcp = gcp_rmse[i]  # GCP bar height (current)
    y2_gcp = gcp_rmse[i + 1]  # GCP bar height (next model)
    ax.plot([x1_gcp, x2_gcp], [y1_gcp, y2_gcp], color='darkred', linestyle='--', linewidth=1.5, label='_nolegend_')  # Add connecting line

# Connect ICP bars with lines
for i in range(len(models) - 1):
    x1_icp = x[i] - bar_width / 2  # ICP bar position (current)
    x2_icp = x[i + 1] - bar_width / 2  # ICP bar position (next model)
    y1_icp = icp_rmse[i]  # ICP bar height (current)
    y2_icp = icp_rmse[i + 1]  # ICP bar height (next model)
    ax.plot([x1_icp, x2_icp], [y1_icp, y2_icp], color='darkblue', linestyle='--', linewidth=1.5, label='_nolegend_')  # Add connecting line

# Show RMSE values on each bar (optional)
def add_value_labels(rects, offset=3):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, offset),  # Offset for text
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, color='black')

add_value_labels(rects1)
add_value_labels(rects2)

# Improve layout
plt.grid(axis='y', linestyle='--', alpha=0.7)  # Add horizontal grid lines
plt.tight_layout()
plt.show()

x_img, y_img = polynomial3DD2(x_GCP, y_GCP, X_GCP, Y_GCP, Z_GCP, X_Ground, Y_Ground, Z_Ground)

# Round the coordinates and convert to integer type in one step
x_rounded = np.round(x_img).astype(int)
y_rounded = np.round(y_img).astype(int)

# Create a mask for valid indices
valid_mask = (
    (y_rounded >= 0) & (y_rounded < image_data.shape[0]) & (x_rounded >= 0) & (x_rounded < image_data.shape[1])
)

# Initialize img_ground with zeros
img_ground = np.zeros(x_img.shape[0], dtype=image_data.dtype)

# Apply the mask and retrieve valid pixel values
# img_ground[valid_mask] = image_data[x_rounded[valid_mask], y_rounded[valid_mask], ][:,0]
img_ground[valid_mask] = image_data[y_rounded[valid_mask], x_rounded[valid_mask]][:,0]

# Initialize a matrix with the size (Y_vector.size, X_vector.size)
output_matrix = np.zeros((Y_indices.size, X_indices.size), dtype=img_ground.dtype)

# Find the corresponding indices of X_Ground and Y_Ground in X_vector and Y_vector
x_indices = np.searchsorted(Y_indices, Y_Ground)
y_indices = np.searchsorted(X_indices, X_Ground)

# Use valid_mask to place img_ground values in the output matrix at the correct positions
output_matrix[x_indices[valid_mask], y_indices[valid_mask]] = img_ground[valid_mask]

# output_matrix = cv2.flip(output_matrix, 0) 
# cv2.imwrite("NearestNeighbor.jpg", output_matrix)

plt.imshow(output_matrix, origin='lower', cmap='gray')  # 'gray' is commonly used for single-channel images
plt.colorbar(label='Pixel Value')  # Add a colorbar for reference
plt.xlabel('X Coordinate')
plt.ylabel('Y Coordinate')
plt.title('Output Matrix Using Nearest Neighbor')
plt.show()

# Vectorized bilinear interpolation function
def bilinear_interpolation_vectorized(image_data, x_img, y_img):
    image_data = np.vstack([image_data, image_data[-1:, :]])
    image_data = np.hstack([image_data, image_data[:, -1:]])

    x_int = np.floor(x_img).astype(int)
    y_int = np.floor(y_img).astype(int)

    # Fractional parts
    x_frac = x_img - x_int
    y_frac = y_img - y_int

    # Gather four neighboring pixel values for all points in a vectorized manner
    L00 = image_data[x_int, y_int, 0]
    L10 = image_data[x_int + 1, y_int, 0]
    L01 = image_data[x_int, y_int + 1, 0]
    L11 = image_data[x_int + 1, y_int + 1, 0]

    # Calculate interpolated values using bilinear interpolation formula
    DN = (L00 * (1 - x_frac) * (1 - y_frac) +
          L10 * x_frac * (1 - y_frac) +
          L01 * (1 - x_frac) * y_frac +
          L11 * x_frac * y_frac)

    return np.round(DN).astype(int)

valid_mask = (y_img >= 0) & (y_img < image_data.shape[0]) & (x_img >= 0) & (x_img < image_data.shape[1])

result = bilinear_interpolation_vectorized(image_data, y_img[valid_mask], x_img[valid_mask])

img_ground = np.zeros(x_img.shape[0], dtype=image_data.dtype)
img_ground[valid_mask] = result


# Initialize a matrix with the size (Y_vector.size, X_vector.size)
output_matrix = np.zeros((Y_indices.size, X_indices.size), dtype=img_ground.dtype)

# Find the corresponding indices of X_Ground and Y_Ground in X_vector and Y_vector
x_indices = np.searchsorted(Y_indices, Y_Ground)
y_indices = np.searchsorted(X_indices, X_Ground)

# Use valid_mask to place img_ground values in the output matrix at the correct positions
output_matrix[x_indices[valid_mask], y_indices[valid_mask]] = img_ground[valid_mask]

# output_matrix = cv2.flip(output_matrix, 0) 
# cv2.imwrite("BilinearInterpolarion.jpg", output_matrix)

plt.imshow(output_matrix, origin='lower', cmap='gray')  # 'gray' is commonly used for single-channel images
plt.colorbar(label='Pixel Value')  # Add a colorbar for reference
plt.xlabel('X Coordinate')
plt.ylabel('Y Coordinate')
plt.title('Output Matrix Using Bilinear Interpolation')
plt.show()