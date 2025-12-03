import cv2
import numpy as np
import os
import glob
import sys

# Import the calculator class
# Ensure the directory is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from geometry_annotator import SpineGeometryCalculator

class SpineAnnotationVisualizer:
    def __init__(self, mask_path):
        self.mask_path = mask_path
        self.calculator = SpineGeometryCalculator(mask_path)
        
        # Create visualization image (RGB)
        # Normalize mask for visibility
        mask_norm = (self.calculator.mask - self.calculator.mask.min()) / (self.calculator.mask.max() - self.calculator.mask.min() + 1e-8) * 255
        self.viz_image = cv2.cvtColor(mask_norm.astype(np.uint8), cv2.COLOR_GRAY2RGB)

    def annotate_and_save(self, output_path):
        # Get metrics and lines from the calculator
        metrics, lines = self.calculator.calculate_metrics()
        
        # Draw Lines
        for name, (p1, p2) in lines.items():
            pt1 = (int(p1[0]), int(p1[1]))
            pt2 = (int(p2[0]), int(p2[1]))
            
            if "Top" in name:
                color = (0, 255, 0) # Green for Top
            else:
                color = (0, 0, 255) # Red for Bottom
                
            cv2.line(self.viz_image, pt1, pt2, color, 2)
            
        # Draw Text (Wedge Angles)
        # We want to place the text near the vertebra
        for name, val in self.calculator.label_map.items():
            wedge_key = f"{name}_Wedge_Angle"
            if wedge_key in metrics:
                angle = metrics[wedge_key]
                
                # Find a place to put text (e.g., center of the vertebra)
                # We can use the center of the Top line as a reference
                top_key = f"{name}_Top"
                if top_key in lines:
                    p1, p2 = lines[top_key]
                    center_x = int((p1[0] + p2[0]) / 2)
                    center_y = int((p1[1] + p2[1]) / 2)
                    
                    text = f"{angle:.1f} deg"
                    cv2.putText(self.viz_image, text, (center_x - 20, center_y + 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        cv2.imwrite(output_path, self.viz_image)
        print(f"Annotated image saved to {output_path}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Visualize spine geometry annotations on masks.")
    parser.add_argument("--mask_dir", type=str, default=r"d:\GP\main\phase_2\Multi_task\BiLUnet-Lumbar-Spine\Data\masks", help="Directory containing mask images")
    parser.add_argument("--output_dir", type=str, default=r"d:\GP\main\phase_2\Multi_task\BiLUnet-Lumbar-Spine\Data\annotated_masks", help="Directory to save annotated images")
    
    args = parser.parse_args()
    
    mask_dir = args.mask_dir
    output_dir = args.output_dir
    
    os.makedirs(output_dir, exist_ok=True)
    
    mask_files = glob.glob(os.path.join(mask_dir, "*.png")) + \
                 glob.glob(os.path.join(mask_dir, "*.jpg"))
    
    for mask_path in mask_files:
        try:
            print(f"Visualizing {os.path.basename(mask_path)}...")
            visualizer = SpineAnnotationVisualizer(mask_path)
            
            output_path = os.path.join(output_dir, "viz_" + os.path.basename(mask_path))
            visualizer.annotate_and_save(output_path)
            
        except Exception as e:
            print(f"Error: {e}")
