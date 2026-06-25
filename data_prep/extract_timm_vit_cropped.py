import os
import cv2
import timm
import torch
import pickle

import numpy as np
import albumentations as A
import torch.multiprocessing as mp

from PIL import Image
from glob import glob
from tqdm import tqdm
from torch.amp import autocast
from albumentations.pytorch import ToTensorV2

# define model
model = "timm/eva02_enormous_patch14_clip_224.laion2b_plus"
img_size = 224

# Adjust as needed
num_gpus = 4
batch_size = 32

# Define paths
input_folder = "./data/images"
output_folder = f"./data/precalculated_features/timm-{img_size}-{model.split('/')[-1]}/images-cutted/" # Dynamically extract the model name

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
        A.Resize(height=intermediate_image_size[0], width=intermediate_image_size[1], interpolation=cv2.INTER_CUBIC, p=1.0),
        A.Crop(x_min=left, x_max=intermediate_image_size[1] - right, y_min=up, y_max=intermediate_image_size[0] - down, p=1.0),
    ])

# generate static cut_transformations dict
cut_transformations = {}
for crop_name, crop_config in image_cropping_configs.items():
    cut_transformations[crop_name] = get_transforms(crop_config)

# Set enivroment vars
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
cv2.setNumThreads(2)

def process_png_files_chunk(args):
    torch.set_num_threads(2)
    model, png_files_chunk, input_folder, output_folder, gpu_id, batch_size = args

    # Set device for this process
    device = f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu'
    torch.cuda.set_device(device)

    # Load model
    model = timm.create_model(model, pretrained=True)

    # Transformation
    transform = A.Compose([
        A.Resize(height=img_size, width=img_size, interpolation=cv2.INTER_AREA),
        A.Normalize(mean=model.default_cfg['mean'], std=model.default_cfg['std']),
        ToTensorV2()
    ])

    model.to(device)
    model.eval()

    # Optionally enable fp16 mode on the model by converting it to half precision
    # model.half()

    batch_images = []
    batch_file_names = []

    for png_file in tqdm(png_files_chunk, desc=f"Using GPU {gpu_id}", leave=True, position=gpu_id):
        image = Image.open(png_file).convert("RGB")
        image_np = np.array(image)
        # Apply the cut_transformations
        crop = os.path.splitext(os.path.basename(png_file))[0].split('_')[0]
        if crop != "wheat":
            image_np = cut_transformations[crop](image=image_np)['image']
        batch_images.append(image_np)
        batch_file_names.append(png_file)

        # Process batch when full
        if len(batch_images) == batch_size:
            inputs = torch.stack([transform(image=img)["image"] for img in batch_images]).to(device)

            with torch.no_grad(), autocast(device_type='cuda'):
                features = model.forward_features(inputs)
                batch_features = features.mean(dim=1)  # Mean pooling über Patches

            # Save each feature vector separately
            for i, feat in enumerate(batch_features):
                rel_path = os.path.relpath(batch_file_names[i], input_folder)
                save_path = os.path.join(output_folder, f"{rel_path[:-4]}.pkl")
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                with open(save_path, 'wb') as f:
                    pickle.dump(feat.cpu(), f)

            # Clear the batch
            batch_images, batch_file_names = [], []

    # Process remaining images in the last incomplete batch
    if batch_images:
        inputs = torch.stack([transform(image=img)["image"] for img in batch_images]).to(device)

        with torch.no_grad(), autocast(device_type='cuda'):
            features = model.forward_features(inputs)
            batch_features = features.mean(dim=1)  # Mean pooling über Patches

        for i, feat in enumerate(batch_features):
            rel_path = os.path.relpath(batch_file_names[i], input_folder)
            save_path = os.path.join(output_folder, f"{rel_path[:-4]}.pkl")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'wb') as f:
                pickle.dump(feat.cpu(), f)

    return f"GPU {gpu_id} finished {sum(len(chk) for chk in png_files_chunk)} png files"



if __name__ == "__main__":
    # List all png_file directories
    png_files = glob(os.path.join(input_folder, "**", "*.png"), recursive=True)

    not_paths = [
        "./data/images/wheat",
    ]
    
    png_files = [f for f in png_files if not any(f.startswith(p) for p in not_paths)]

    total_png_files = len(png_files)
    chunk_size = total_png_files // num_gpus
    chunks = []
    start = 0
    for i in range(num_gpus):
        end = start + chunk_size
        if i == num_gpus - 1:  # include remainder in the last chunk
            end = total_png_files
        chunks.append(png_files[start:end])
        start = end

    # Prepare argument list: each GPU gets its contiguous chunk of png_files.
    args_list = [(model, chunk, input_folder, output_folder, gpu_id, batch_size) 
                 for gpu_id, chunk in enumerate(chunks)]

    # Use a multiprocessing pool with one process per GPU
    with mp.Pool(processes=num_gpus) as pool:
        for result in pool.imap_unordered(process_png_files_chunk, args_list):
            print(result)