import numpy as np
import cv2
import os
import csv
import glob
import math

class SpineGeometryCalculator:
    def __init__(self, mask_path):
        self.mask_path = mask_path
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Mask not found at {mask_path}")
        
        # Load mask
        self.mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if self.mask is None:
             raise ValueError("Failed to load image. Check format.")

        # Handle RGB
        if len(self.mask.shape) > 2:
            self.mask = self.mask[:, :, 0]

        # 1. Clean and Auto-detect labels
        self.label_map = self._detect_vertebrae()

    def _detect_vertebrae(self):
        """
        Filters noise and identifies vertebral bodies.
        Assumes vertebrae are the largest connected components.
        Handles cases where a single label might have multiple disjoint parts (vertebral body vs posterior elements).
        We want the MAIN vertebral body (anterior part).
        """
        unique_vals = np.unique(self.mask)
        unique_vals = unique_vals[unique_vals != 0] # Exclude background
        
        regions = []
        for val in unique_vals:
            # Create binary mask for this value
            binary = (self.mask == val).astype(np.uint8)
            
            # Find connected components for this label
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
            
            # stats: [left, top, width, height, area]
            # We want the largest component (usually the vertebral body)
            # Skip label 0 (background of the binary mask)
            if num_labels > 1:
                largest_label_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                area = stats[largest_label_idx, cv2.CC_STAT_AREA]
                
                # Filter small noise (e.g., < 200 pixels)
                if area > 200: 
                    # Get centroid of the largest component
                    cy = int(centroids[largest_label_idx][1])
                    cx = int(centroids[largest_label_idx][0])
                    
                    # Store info. We might have multiple valid regions if the mask is messy,
                    # but typically we expect one main body per label value.
                    # However, the user said "each gray level has a big region and small one".
                    # By taking the largest component, we select the "big region" (vertebral body).
                    regions.append({'val': val, 'cy': cy, 'cx': cx, 'area': area})
        
        # Sort by vertical position (Top to Bottom)
        regions.sort(key=lambda x: x['cy'])
        
        # Map to generic names V1, V2... (representing L1, L2 etc if cropped to lumbar)
        label_map = {}
        for i, r in enumerate(regions):
            label_map[f"Vertebra_{i+1}"] = r['val']
            
        return label_map

    def _get_contour_corners(self, region_val):
        """
        Finds the 4 'corners' of the MAIN vertebral body using minAreaRect.
        Returns: top_left, top_right, bottom_left, bottom_right (sorted by position)
        """
        # Create binary mask for the specific value
        binary_full = (self.mask == region_val).astype(np.uint8)
        
        # Isolate the largest component again to ensure we don't include posterior elements in hull
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_full, connectivity=8)
        if num_labels <= 1: return None
        
        largest_label_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        binary_body = (labels == largest_label_idx).astype(np.uint8)
        
        contours, _ = cv2.findContours(binary_body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return None
        
        # Take the largest contour (should be the only one now)
        cnt = max(contours, key=cv2.contourArea)
        
        # 1. Get Minimum Area Rectangle
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        
        # 2. Find the closest points on the contour to these box corners
        anatomical_corners = []
        for box_pt in box:
            dists = np.linalg.norm(cnt[:, 0, :] - box_pt, axis=1)
            min_idx = np.argmin(dists)
            anatomical_corners.append(cnt[min_idx, 0, :])
            
        anatomical_corners = np.array(anatomical_corners)
        
        # 3. Sort corners
        # Sort by Y to separate Top/Bottom
        ind_y = np.argsort(anatomical_corners[:, 1])
        top_two = anatomical_corners[ind_y[:2]]
        bottom_two = anatomical_corners[ind_y[2:]]
        
        # Sort by X to get Left/Right
        top_two = top_two[np.argsort(top_two[:, 0])] # TL, TR
        bottom_two = bottom_two[np.argsort(bottom_two[:, 0])] # BL, BR
        
        return top_two[0], top_two[1], bottom_two[0], bottom_two[1]

    def get_endplate_line(self, region_val, which='top'):
        """
        Returns the start and end points of the endplate line and its angle.
        """
        corners = self._get_contour_corners(region_val)
        if corners is None: return None, None, None
        
        tl, tr, bl, br = corners
        
        if which == 'top':
            p1, p2 = tl, tr
        else:
            p1, p2 = bl, br
            
        # Calculate Angle
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        angle_deg = np.degrees(np.arctan2(dy, dx))
        
        return p1, p2, angle_deg

    def calculate_metrics(self):
        results = {}
        # Store line coordinates for visualization: { 'Vertebra_1_Top': (p1, p2), ... }
        lines = {} 
        
        # 1. Vertebral Body Angles (Wedge Angles)
        for name, val in self.label_map.items():
            # Top Endplate
            p1_top, p2_top, angle_top = self.get_endplate_line(val, 'top')
            # Bottom Endplate
            p1_bot, p2_bot, angle_bot = self.get_endplate_line(val, 'bottom')
            
            if angle_top is not None and angle_bot is not None:
                wedge_angle = abs(angle_top - angle_bot)
                results[f"{name}_Wedge_Angle"] = wedge_angle
                results[f"{name}_Kyphosis_Lordosis"] = "Lordotic" if angle_top < angle_bot else "Kyphotic"
                
                # Save lines for viz
                lines[f"{name}_Top"] = (p1_top, p2_top)
                lines[f"{name}_Bottom"] = (p1_bot, p2_bot)
            else:
                # Fill with NaN or 0 if detection failed
                results[f"{name}_Wedge_Angle"] = 0
                results[f"{name}_Kyphosis_Lordosis"] = "Unknown"

        # 2. Intervertebral Disc Angles
        # Sort by index V1, V2, V3...
        sorted_regions = sorted(self.label_map.items(), key=lambda x: int(x[0].split('_')[1]))
        
        for i in range(len(sorted_regions) - 1):
            name1, val1 = sorted_regions[i] # Upper Vertebra (e.g., L1)
            name2, val2 = sorted_regions[i+1] # Lower Vertebra (e.g., L2)
            
            # Disc Angle = Inf(Upper) - Sup(Lower)
            # We need to re-calculate or retrieve angles. 
            # Ideally we cache them, but calling get_endplate_line is cheap enough.
            _, _, angle_inf_upper = self.get_endplate_line(val1, 'bottom')
            _, _, angle_sup_lower = self.get_endplate_line(val2, 'top')
            
            if angle_inf_upper is not None and angle_sup_lower is not None:
                disc_angle = abs(angle_inf_upper - angle_sup_lower)
                # Naming convention: Disc_Angle_Vertebra_1_Vertebra_2
                results[f"Disc_Angle_{name1}_{name2}"] = disc_angle
            else:
                results[f"Disc_Angle_{name1}_{name2}"] = 0

        return results, lines

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Calculate spine geometry metrics from masks.")
    parser.add_argument("--mask_dir", type=str, default=r"d:\GP\main\phase_2\Multi_task\BiLUnet-Lumbar-Spine\Data\masks", help="Directory containing mask images")
    parser.add_argument("--image_dir", type=str, default=r"d:\GP\main\phase_2\Multi_task\BiLUnet-Lumbar-Spine\Data\images", help="Directory containing original images")
    parser.add_argument("--output_csv", type=str, default="geometry_results.csv", help="Output CSV file path")
    
    args = parser.parse_args()

    mask_dir = args.mask_dir
    image_dir = args.image_dir
    output_csv = args.output_csv
    
    if not os.path.exists(mask_dir):
        print(f"Error: Mask directory not found at {mask_dir}")
        exit()

    mask_files = glob.glob(os.path.join(mask_dir, "*.png")) + \
                 glob.glob(os.path.join(mask_dir, "*.jpg")) + \
                 glob.glob(os.path.join(mask_dir, "*.nii.gz"))
    
    if not mask_files:
        print(f"No mask files found in {mask_dir}")
        exit()

    all_results = []
    
    # We need to collect ALL possible keys first to ensure CSV header is complete
    # But keys depend on the number of vertebrae found.
    # We will collect all results in a list of dicts, then find the union of all keys.
    
    print(f"Found {len(mask_files)} masks. Processing...")

    for mask_path in mask_files:
        filename = os.path.basename(mask_path)
        image_path = os.path.join(image_dir, filename)
        
        print(f"Processing: {filename}")
        
        try:
            calculator = SpineGeometryCalculator(mask_path)
            metrics, _ = calculator.calculate_metrics()
            
            row = {'image_path': image_path, 'mask_path': mask_path}
            row.update(metrics)
            
            all_results.append(row)
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    if all_results:
        # Collect all unique keys from all rows
        all_keys = set()
        for row in all_results:
            all_keys.update(row.keys())
            
        # Define header order
        # Start with paths
        header = ['image_path', 'mask_path']
        # Sort the rest of the keys
        metric_keys = sorted([k for k in all_keys if k not in header])
        header.extend(metric_keys)
        
        try:
            with open(output_csv, 'w', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=header)
                writer.writeheader()
                writer.writerows(all_results)
            print(f"\nSuccessfully saved results to {output_csv}")
        except IOError as e:
            print(f"Error writing CSV: {e}")
