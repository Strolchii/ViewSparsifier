import cv2

import numpy as np
import albumentations as A

from albumentations.pytorch import ToTensorV2


def get_transforms_train(image_size,
                         mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225],
                         ):
        
    return A.Compose([
            A.ImageCompression(quality_range=(93, 100), p=0.5),
            A.Resize(image_size[0], image_size[1], interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
            A.ColorJitter(brightness=0.115, contrast=0.115, saturation=0.115, hue=0.065, p=0.5),
            A.OneOf([
                A.AdvancedBlur(blur_limit=(3, 3), sigma_x_limit=(0.1, 0.5), p=1.0),
                A.Sharpen(alpha=(0.1, 0.3), lightness=(0.7, 1.0), p=1.0),
            ], p=0.3),
            A.OneOf([
                A.GridDropout(ratio=0.5, p=1.0),
                A.CoarseDropout(
                    num_holes_range=(7, 13),
                    hole_height_range=(0.055, 0.105),
                    hole_width_range=(0.055, 0.105),
                    fill=0,
                    p=1.0),
            ], p=0.3),
            A.Normalize(mean, std),
            ToTensorV2(),
        ])
          

def get_transforms_val(image_size,
                       mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225],
                       ):
    
    return A.Compose([
        A.Resize(image_size[0], image_size[1], interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
        A.Normalize(mean, std),
        ToTensorV2(),
        ])