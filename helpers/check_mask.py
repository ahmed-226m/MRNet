import numpy as np
from PIL import Image
import os

mask_path = r'd:\GP\main\phase_2\Multi_task\BiLUnet-Lumbar-Spine\Data\masks\35254eae-6998-43e7-8e30-f8876119d767.png'

if os.path.exists(mask_path):
    img = np.array(Image.open(mask_path))
    print(f'Unique values: {np.unique(img)}')
    print(f'Shape: {img.shape}')
else:
    print("File not found")
