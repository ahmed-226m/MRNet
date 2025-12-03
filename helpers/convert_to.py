import nibabel as nib
import numpy as np
import os
import glob
from PIL import Image

def generate_sagittal_slices(nifti_path, output_dir, file_prefix):
    try:
        # Load the NIfTI file
        img = nib.load(nifti_path)
        data = img.get_fdata()
        header = img.header
        zooms = header.get_zooms()

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Calculate middle slice for Sagittal (X-axis)
        x_mid = data.shape[0] // 2
        
        # Extract slice and rotate 90 degrees to match Vis.py orientation
        # data[x_mid, :, :] is (Y, Z). rot90 makes it (Z, Y) oriented correctly up/down
        sagittal_slice = np.rot90(data[x_mid, :, :])

        # Normalize to 0-255 and convert to uint8
        sagittal_slice = (sagittal_slice - sagittal_slice.min()) / (sagittal_slice.max() - sagittal_slice.min() + 1e-8) * 255
        sagittal_slice = sagittal_slice.astype(np.uint8)

        # Convert numpy array to PIL Image in grayscale mode
        pil_image = Image.fromarray(sagittal_slice, mode='L') 

        # Fix Aspect Ratio (Decompress Height)
        # sagittal_slice shape is (Height, Width) corresponding to (Z, Y)
        # Physical Ratio: Height (Z) should be scaled by (z_spacing / y_spacing)
        aspect_ratio = zooms[2] / zooms[1]
        
        new_width = pil_image.width
        new_height = int(pil_image.height * aspect_ratio)
        
        # Resize to correct aspect ratio
        pil_image = pil_image.resize((new_width, new_height), Image.LANCZOS)

        # Save the processed PIL Image directly (No padding)
        output_filename = os.path.join(output_dir, f'{file_prefix}_sagittal_slice.png')
        pil_image.save(output_filename)

        print(f'Generated sagittal slice for {file_prefix}. Size: {pil_image.size}')

    except Exception as e:
        print(f"Error processing {nifti_path}: {e}")


# Define base paths
base_data_path = "/content/data"
images_path = os.path.join(base_data_path, "images")
masks_path = os.path.join(base_data_path, "masks")

# Define output directories for Slices
slices_images_output_path = os.path.join(base_data_path, "slices_images")
slices_masks_output_path = os.path.join(base_data_path, "slices_masks")

# Create output directories
os.makedirs(slices_images_output_path, exist_ok=True)
os.makedirs(slices_masks_output_path, exist_ok=True)

print("Generating Sagittal Slices for images...")
# Process image files
image_files = glob.glob(os.path.join(images_path, "*.nii.gz"))
for img_file in image_files:
    filename_without_ext = os.path.basename(img_file).replace('.nii.gz', '')
    generate_sagittal_slices(img_file, slices_images_output_path, filename_without_ext)

print("\nGenerating Sagittal Slices for masks...")
# Process mask files
mask_files = glob.glob(os.path.join(masks_path, "*.nii.gz"))
for mask_file in mask_files:
    filename_without_ext = os.path.basename(mask_file).replace('.nii.gz', '')
    generate_sagittal_slices(mask_file, slices_masks_output_path, filename_without_ext)

print("\nSlice generation complete.")
print(f"Image Slices saved to: {slices_images_output_path}")
print(f"Mask Slices saved to: {slices_masks_output_path}")