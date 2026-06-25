import os
import cv2

import albumentations as A

from typing import Dict
from pathlib import Path


image_cropping_configs = {
        "mustard": {
            # rescaling to 3042 x 4032
            "image_size": (3024, 4032), 
            # Coordinates for cropping: the number of pixels to remove from each side
            "left":     0,    # Crop 0 pixels from the left side                
            "right":    0,     # Crop 0 pixels from the right side
            "up":       200,   # Crop 200 pixels from the top
            "down":     80    # Crop 80 pixels from the bottom
        },
        "okra": {
            "image_size": (3024, 4032),
            "left": 0,
            "right": 0,  
            "up": 0,     
            "down": 350     
        },
        "radish": {
            "image_size": (3024, 4032),
            "left": 0,
            "right": 0,  
            "up": 280,     
            "down": 0     
        },
        # "wheat": {
        #     "image_size": (3024, 4032),
        #     "left": 0,
        #     "right": 0,  
        #     "up": 0,     
        #     "down": 0     
        # }
    }


# Function to generate image transformation pipeline
def get_transforms(cropping_config):
    intermediate_image_size = cropping_config['image_size']
    left = cropping_config['left']
    right = cropping_config['right']
    up = cropping_config['up']
    down = cropping_config['down']

    return A.Compose([
        A.Resize(intermediate_image_size[0], intermediate_image_size[1], interpolation=cv2.INTER_CUBIC, p=1.0),
        A.Crop(x_min=left, x_max=intermediate_image_size[1] - right, y_min=up, y_max=intermediate_image_size[0] - down, p=1.0),
    ])


# Function to process and save images after transformations
def process_and_save_images(image_path: str, output_folder: str, cropping_configs: Dict):
    # Create the output directory if it doesn't exist
    Path(output_folder).mkdir(parents=True, exist_ok=True)

    # List all subdirectories in the base directory (representing different plants)
    for plant in ['mustard', 'okra', 'radish']:
        plant_path = os.path.join(image_path, plant)

        if os.path.isdir(plant_path):  # Ensure it's a directory (representing a plant)
            # Loop through the specimens (e.g., p1, p2, p3, etc.)
            for specimen_dir in os.listdir(plant_path):
                if specimen_dir.startswith('p'):  # Check if the directory name starts with 'p' (p1, p2, etc.)
                    specimen_path = os.path.join(plant_path, specimen_dir)

                    # Loop through the day directories (e.g., d1, d2, etc.)
                    for day_dir in os.listdir(specimen_path):
                        if day_dir.startswith('d'):  # Check if the directory name starts with 'd' (d1, d2, etc.)
                            day_path = os.path.join(specimen_path, day_dir)

                            # Loop through the height levels (e.g., L1, L2, etc.)
                            for height_dir in os.listdir(day_path):
                                if height_dir.startswith('L'):  # Check if the directory name starts with 'L' (L1, L2, etc.)
                                    height_path = os.path.join(day_path, height_dir)

                                    # Loop through all PNG files in this directory
                                    for image_file in os.listdir(height_path):
                                        # Check if the file is a PNG image
                                        if image_file.endswith('.png'):                                            
                                            input_path = os.path.join(height_path, image_file)

                                            # Read the image
                                            img = cv2.imread(input_path)
                                            if img is None:
                                                print(f"Failed to read image: {input_path}")
                                                continue  # Skip to the next image if reading fails

                                            # Apply the transformations
                                            transform = get_transforms(cropping_configs[plant])
                                            transformed_img = transform(image=img)['image']

                                            # Ensure the transformed image is valid
                                            if transformed_img is not None:
                                                # Preserve the input folder structure in the output folder
                                                output_dir = os.path.join(output_folder, plant, specimen_dir, day_dir, height_dir)
                                                Path(output_dir).mkdir(parents=True, exist_ok=True)  # Create the directory if it doesn't exist

                                                # Save the transformed image to the corresponding subdirectory
                                                output_image_path = os.path.join(output_dir, image_file)
                                                cv2.imwrite(output_image_path, transformed_img)
                                            else:
                                                print(f"Transformation failed for: {input_path}")


# Input and output folder paths
input_folder = "./data/images/"
output_folder = "./data/images-cutted/"

# Process and save the images
process_and_save_images(input_folder, output_folder, image_cropping_configs)