import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np
import os

def visualize_nii_3_planes(nii_path, title=None):
    """
    Visualizes a .nii.gz image in Axial, Sagittal, and Coronal planes.
    Displays the middle slice of the whole image without cropping.
    Corrects for aspect ratio using voxel dimensions.
    
    Args:
        nii_path (str): Path to the .nii.gz file.
        title (str, optional): Title for the plot. Defaults to filename.
    """
    if not os.path.exists(nii_path):
        print(f"Error: File not found at {nii_path}")
        return

    # Load the NIfTI file
    img = nib.load(nii_path)
    data = img.get_fdata()
    header = img.header
    zooms = header.get_zooms()

    print(f"--- Image Info ---")
    print(f"File: {os.path.basename(nii_path)}")
    print(f"Shape: {data.shape}")
    print(f"Voxel Spacing (x, y, z): {zooms[:3]}")
    print(f"Data Type: {data.dtype}")
    print(f"------------------")

    # Check dimensions
    if len(data.shape) < 3:
        print(f"Expected at least 3D image, got shape {data.shape}")
        return
    
    # Handle 4D images (e.g., fMRI time series) by taking the first volume
    if len(data.shape) == 4:
        print(f"4D image detected {data.shape}, visualizing first volume.")
        data = data[..., 0]

    # Calculate middle slices
    x_mid = data.shape[0] // 2
    y_mid = data.shape[1] // 2
    z_mid = data.shape[2] // 2

    if title is None:
        title = os.path.basename(nii_path)

    # Calculate aspect ratios for display
    # zooms is (x_spacing, y_spacing, z_spacing)
    # Sagittal view (rot90): Rows=Z, Cols=Y -> aspect = z_spacing / y_spacing
    aspect_sag = zooms[2] / zooms[1]
    
    # Coronal view (rot90): Rows=Z, Cols=X -> aspect = z_spacing / x_spacing
    aspect_cor = zooms[2] / zooms[0]
    
    # Axial view (rot90): Rows=Y, Cols=X -> aspect = y_spacing / x_spacing
    aspect_ax = zooms[1] / zooms[0]

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"{title}\nShape: {data.shape}", fontsize=16)

    # Plot settings
    cmap = 'gray'

    # Sagittal View (Slice along X-axis)
    # Rotated 90 degrees for standard medical viewing orientation
    slice_sag = np.rot90(data[x_mid, :, :])
    print(f"Sagittal Slice (2D) Shape: {slice_sag.shape}")
    axes[0].imshow(slice_sag, cmap=cmap, aspect=aspect_sag)
    axes[0].set_title(f'Sagittal (X={x_mid})\nAspect: {aspect_sag:.2f}')
    # axes[0].axis('off') # Commented out to show dimensions

    # Coronal View (Slice along Y-axis)
    slice_cor = np.rot90(data[:, y_mid, :])
    print(f"Coronal Slice (2D) Shape: {slice_cor.shape}")
    axes[1].imshow(slice_cor, cmap=cmap, aspect=aspect_cor)
    axes[1].set_title(f'Coronal (Y={y_mid})\nAspect: {aspect_cor:.2f}')
    # axes[1].axis('off') # Commented out to show dimensions

    # Axial View (Slice along Z-axis)
    slice_ax = np.rot90(data[:, :, z_mid])
    print(f"Axial Slice (2D) Shape: {slice_ax.shape}")
    axes[2].imshow(slice_ax, cmap=cmap, aspect=aspect_ax)
    axes[2].set_title(f'Axial (Z={z_mid})\nAspect: {aspect_ax:.2f}')
    # axes[2].axis('off') # Commented out to show dimensions

    plt.tight_layout()
    plt.show()


# Example usage:
# Replace with your actual file path
file_path = r"path/to/your/image.nii.gz"
visualize_nii_3_planes(file_path)
