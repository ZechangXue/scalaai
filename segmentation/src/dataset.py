"""
Dataset Class - Load images and masks, apply data augmentation
"""
# ================================================================
# This module provides the core dataset and data-loading pipeline
# for the IMA/IMV semantic segmentation task in surgical videos.
#
# Main functionalities:
# 1. Load images and their corresponding masks (IMA/IMV labels)
# 2. Perform data augmentation using Albumentations
# 3. Provide standardized PyTorch Dataset and DataLoader interfaces
# 4. Support K-Fold Cross Validation for robust model evaluation
# ================================================================

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class IMASegmentationDataset(Dataset):
    """
    IMA/IMV Semantic Segmentation Dataset
    
    Args:
        image_dir: Path to image folder
        mask_dir: Path to mask folder
        image_height: Image height
        image_width: Image width
        transform: Albumentations transform
        is_training: Training mode (affects augmentation strategy)
    """
    
    def __init__(
        self,
        image_dir,
        mask_dir,
        image_height=512,
        image_width=512,
        transform=None,
        is_training=True
    ):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_height = image_height
        self.image_width = image_width
        self.transform = transform
        self.is_training = is_training
        
        # Get all image files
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


def create_kfold_dataloaders(config, fold_idx, return_test_loader=False):
    """
    Create K-fold cross-validation dataloaders (two-stage split strategy)
    
    Args:
        config: Configuration module
        fold_idx: Current fold index (0 to NUM_FOLDS-1)
        return_test_loader: Whether to return test loader
    
    Returns:
        train_loader, val_loader, test_loader (if return_test_loader=True)
        or train_loader, val_loader (if return_test_loader=False)
    """
    from torch.utils.data import DataLoader
    from sklearn.model_selection import KFold
    import re
    from collections import defaultdict
    
    # Create full dataset to get file list
    full_dataset = IMASegmentationDataset(
        image_dir=config.IMAGE_DIR,
        mask_dir=config.MASK_DIR,
        image_height=config.IMAGE_HEIGHT,
        image_width=config.IMAGE_WIDTH,
        transform=None,
        is_training=True
    )
    
    # Group by video ID
    video_groups = defaultdict(list)
    for idx, filename in enumerate(full_dataset.image_files):
        # Extract video ID from filename: "Lap-AR-1-1_001640.png" -> "Lap-AR-1-1"
        match = re.match(r'^(.+?)_\d+\.png$', filename)
        if match:
            video_id = match.group(1)
            video_groups[video_id].append(idx)
    
    # Get all video IDs (sorted for reproducibility)
    video_ids = sorted(video_groups.keys())
    
    print(f"\nDetected {len(video_ids)} videos:")
    for vid in video_ids:
        print(f"  {vid}: {len(video_groups[vid])} frames")
    
    # NOTE: Two-stage data split strategy
    # Stage 1: Randomly sample 20% as final test set (not used in any fold)
    # Stage 2: Remaining 80% for 3-fold cross-validation
    print(f"\n[WARNING] Using two-stage random frame-level split (not grouped by video)")
    print(f"   Note: May have data leakage risk, but allows quick model evaluation")
    
    # Get all sample indices
    all_indices = np.arange(len(full_dataset.image_files))
    
    # Stage 1: Split out 20% for final test set
    from sklearn.model_selection import train_test_split
    cv_indices, test_indices = train_test_split(
        all_indices, 
        test_size=0.2, 
        random_state=config.RANDOM_SEED,
        shuffle=True
    )
    
    print(f"\nDataset split:")
    print(f"  Cross-validation set: {len(cv_indices)} frames (80%)")
    print(f"  Final test set: {len(test_indices)} frames (20%) - not used in training")
    
    # Stage 2: K-fold cross-validation on remaining 80% data
    kfold = KFold(n_splits=config.NUM_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    cv_splits = list(kfold.split(cv_indices))
    train_idx, val_idx = cv_splits[fold_idx]
    
    train_indices = cv_indices[train_idx]
    val_indices = cv_indices[val_idx]
    
    print(f"\nFold {fold_idx + 1}/{config.NUM_FOLDS} (on 80% data):")
    print(f"  Train samples: {len(train_indices)} frames ({len(train_indices)/len(all_indices)*100:.1f}%)")
    print(f"  Val samples: {len(val_indices)} frames ({len(val_indices)/len(all_indices)*100:.1f}%)")
    print(f"  Train/Val ratio: {len(train_indices)/len(val_indices):.2f}:1")
    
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
        is_training=True
    )
    train_dataset.image_files = [full_dataset.image_files[i] for i in train_indices]
    
    # Create validation set
    val_dataset = IMASegmentationDataset(
        image_dir=config.IMAGE_DIR,
        mask_dir=config.MASK_DIR,
        image_height=config.IMAGE_HEIGHT,
        image_width=config.IMAGE_WIDTH,
        transform=val_transform,
        is_training=False
    )
    val_dataset.image_files = [full_dataset.image_files[i] for i in val_indices]
    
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
    
    # If needed, create test loader
    if return_test_loader:
        test_dataset = IMASegmentationDataset(
            image_dir=config.IMAGE_DIR,
            mask_dir=config.MASK_DIR,
            image_height=config.IMAGE_HEIGHT,
            image_width=config.IMAGE_WIDTH,
            transform=val_transform,  # Test set uses validation transform (no augmentation)
            is_training=False
        )
        test_dataset.image_files = [full_dataset.image_files[i] for i in test_indices]
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY
        )
        
        print(f"  Test batches: {len(test_loader)}")
        
        return train_loader, val_loader, test_loader
    else:
        return train_loader, val_loader
