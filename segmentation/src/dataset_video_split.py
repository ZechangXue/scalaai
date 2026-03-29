"""
Dataset Class - Video-based train/val split for cross-video generalization evaluation
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import re
from collections import defaultdict


class IMASegmentationDataset(Dataset):
    """
    IMA/IMV/Ureter Semantic Segmentation Dataset
    
    Args:
        image_dir: Path to image folder
        mask_dir: Path to mask folder
        image_height: Image height
        image_width: Image width
        transform: Albumentations transform
        is_training: Training mode (affects augmentation strategy)
        image_files: List of image filenames (optional, if not provided will scan directory)
    """
    
    def __init__(
        self,
        image_dir,
        mask_dir,
        image_height=512,
        image_width=512,
        transform=None,
        is_training=True,
        image_files=None
    ):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_height = image_height
        self.image_width = image_width
        self.transform = transform
        self.is_training = is_training
        
        # Get all image files
        if image_files is not None:
            self.image_files = image_files
        else:
            self.image_files = sorted([
                f for f in os.listdir(image_dir) 
                if f.endswith(('.png', '.jpg', '.jpeg'))
            ])
        
        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {image_dir}!")
        
        print(f"{'Training' if is_training else 'Validation'} set: Found {len(self.image_files)} images")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load mask
        mask_path = os.path.join(self.mask_dir, img_name)
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Corresponding mask not found: {mask_path}")
        
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # Apply transform
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        # Convert to tensors (if not done by transform)
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        if not isinstance(mask, torch.Tensor):
            mask = torch.from_numpy(mask).long()
        
        return image, mask


def get_training_augmentation(config):
    """
    Training data augmentation
    
    Args:
        config: Configuration module with all augmentation parameters
    """
    # If aug_prob is 0, only resize and normalize (paper method)
    if config.AUGMENTATION_PROB == 0.0:
        return get_validation_augmentation(config)
    
    # Otherwise use full augmentation
    transform = A.Compose([
        # Resize
        A.Resize(config.IMAGE_HEIGHT, config.IMAGE_WIDTH, interpolation=cv2.INTER_LINEAR),
        
        # Geometric transforms
        A.HorizontalFlip(p=config.AUG_HORIZONTAL_FLIP_PROB),
        A.VerticalFlip(p=config.AUG_VERTICAL_FLIP_PROB),
        A.RandomRotate90(p=config.AUG_ROTATE90_PROB),
        
        # Color/brightness augmentation
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=config.AUG_BRIGHTNESS_LIMIT, 
                contrast_limit=config.AUG_CONTRAST_LIMIT, 
                p=1.0
            ),
            A.RandomGamma(gamma_limit=config.AUG_GAMMA_LIMIT, p=1.0),
            A.HueSaturationValue(
                hue_shift_limit=config.AUG_HUE_SHIFT_LIMIT,
                sat_shift_limit=config.AUG_SAT_SHIFT_LIMIT,
                val_shift_limit=config.AUG_VAL_SHIFT_LIMIT,
                p=1.0
            ),
        ], p=config.AUGMENTATION_PROB),
        
        # Blur
        A.OneOf([
            A.GaussianBlur(blur_limit=config.AUG_BLUR_LIMIT, p=1.0),
            A.MotionBlur(blur_limit=config.AUG_BLUR_LIMIT, p=1.0),
        ], p=config.AUGMENTATION_PROB * 0.5),
        
        # Noise
        A.OneOf([
            A.GaussNoise(var_limit=config.AUG_NOISE_VAR_LIMIT, p=1.0),
            A.ISONoise(
                color_shift=config.AUG_ISO_NOISE_COLOR_SHIFT, 
                intensity=config.AUG_ISO_NOISE_INTENSITY, 
                p=1.0
            ),
        ], p=config.AUGMENTATION_PROB * 0.3),
        
        # Elastic transform (mild to preserve anatomy)
        A.ElasticTransform(
            alpha=config.AUG_ELASTIC_ALPHA,
            sigma=config.AUG_ELASTIC_SIGMA,
            alpha_affine=config.AUG_ELASTIC_ALPHA_AFFINE,
            p=config.AUGMENTATION_PROB * 0.3
        ),
        
        # Normalize and convert to tensor
        A.Normalize(
            mean=config.NORMALIZE_MEAN,
            std=config.NORMALIZE_STD,
        ),
        ToTensorV2(),
    ])
    return transform


def get_validation_augmentation(config):
    """
    Validation data augmentation (only resize and normalize)
    
    Args:
        config: Configuration module with image size and normalization parameters
    """
    transform = A.Compose([
        A.Resize(config.IMAGE_HEIGHT, config.IMAGE_WIDTH, interpolation=cv2.INTER_LINEAR),
        A.Normalize(
            mean=config.NORMALIZE_MEAN,
            std=config.NORMALIZE_STD,
        ),
        ToTensorV2(),
    ])
    return transform


def create_video_based_dataloaders(config, val_videos=None):
    """
    Create dataloaders with video-based train/val split for cross-video generalization evaluation
    
    Args:
        config: Configuration module
        val_videos: List of video names to use as validation set (e.g., ['Lap-AR-5'])
                   If None, will use config.VAL_VIDEOS
    
    Returns:
        train_loader, val_loader
    """
    
    if val_videos is None:
        val_videos = getattr(config, 'VAL_VIDEOS', ['Lap-AR-5'])
    
    # Get all image files
    all_image_files = sorted([
        f for f in os.listdir(config.IMAGE_DIR) 
        if f.endswith(('.png', '.jpg', '.jpeg'))
    ])
    
    if len(all_image_files) == 0:
        raise ValueError(f"No images found in {config.IMAGE_DIR}!")
    
    # Group by video ID
    video_groups = defaultdict(list)
    for filename in all_image_files:
        # Extract video ID from filename: "Lap-AR-1-1_001640.png" -> "Lap-AR-1-1"
        match = re.match(r'^(.+?)_\d+\.(png|jpg|jpeg)$', filename)
        if match:
            video_id = match.group(1)
            video_groups[video_id].append(filename)
        else:
            print(f"Warning: Cannot extract video ID from filename: {filename}")
    
    # Get all video IDs (sorted for reproducibility)
    all_video_ids = sorted(video_groups.keys())
    
    print("\n" + "=" * 80)
    print("Video-based Train/Val Split")
    print("=" * 80)
    print(f"\nDetected {len(all_video_ids)} videos:")
    for vid in all_video_ids:
        print(f"  {vid}: {len(video_groups[vid])} frames")
    
    # Split train and val based on video names
    train_files = []
    val_files = []
    
    train_video_ids = []
    val_video_ids = []
    
    for video_id in all_video_ids:
        if video_id in val_videos:
            val_files.extend(video_groups[video_id])
            val_video_ids.append(video_id)
        else:
            train_files.extend(video_groups[video_id])
            train_video_ids.append(video_id)
    
    print("\n" + "-" * 80)
    print("Dataset Split:")
    print("-" * 80)
    print(f"\nTraining Videos ({len(train_video_ids)}):")
    for vid in train_video_ids:
        print(f"  - {vid}: {len(video_groups[vid])} frames")
    print(f"Total Training Frames: {len(train_files)} ({len(train_files)/len(all_image_files)*100:.1f}%)")
    
    print(f"\nValidation Videos ({len(val_video_ids)}):")
    for vid in val_video_ids:
        print(f"  - {vid}: {len(video_groups[vid])} frames")
    print(f"Total Validation Frames: {len(val_files)} ({len(val_files)/len(all_image_files)*100:.1f}%)")
    
    print(f"\nTrain/Val ratio: {len(train_files)/len(val_files):.2f}:1")
    print("=" * 80)
    
    if len(train_files) == 0:
        raise ValueError("No training files! Please check VAL_VIDEOS configuration.")
    if len(val_files) == 0:
        raise ValueError("No validation files! Please check VAL_VIDEOS configuration.")
    
    # Set different transforms for training and validation
    train_transform = get_training_augmentation(config)
    val_transform = get_validation_augmentation(config)
    
    # Create training set
    train_dataset = IMASegmentationDataset(
        image_dir=config.IMAGE_DIR,
        mask_dir=config.MASK_DIR,
        image_height=config.IMAGE_HEIGHT,
        image_width=config.IMAGE_WIDTH,
        transform=train_transform,
        is_training=True,
        image_files=sorted(train_files)
    )
    
    # Create validation set
    val_dataset = IMASegmentationDataset(
        image_dir=config.IMAGE_DIR,
        mask_dir=config.MASK_DIR,
        image_height=config.IMAGE_HEIGHT,
        image_width=config.IMAGE_WIDTH,
        transform=val_transform,
        is_training=False,
        image_files=sorted(val_files)
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        drop_last=True  # Drop last incomplete batch to avoid BatchNorm error
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    print(f"\nDataLoader Info:")
    print(f"  Training batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    print(f"  Batch size: {config.BATCH_SIZE}")
    print("=" * 80 + "\n")
    
    return train_loader, val_loader


