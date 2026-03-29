"""
All-in-One Training Script for IMA/IMV Segmentation
Supports: Random split, Video-based split, Cross-validation
"""
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import re
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold, train_test_split
from tqdm import tqdm
from collections import defaultdict
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
import warnings
warnings.filterwarnings('ignore')

import config_new as config

# ============================================================================
# DATASET
# ============================================================================
def sample_train_files_by_video(train_files, cfg):
    stride = getattr(cfg, "FRAME_SAMPLING_STRIDE", None)
    ratio = getattr(cfg, "FRAME_SAMPLING_RATIO", None)
    max_per_video = getattr(cfg, "MAX_TRAIN_FRAMES_PER_VIDEO", None)

    video_groups = defaultdict(list)
    for filename in train_files:
        match = re.match(r'^(.+?)_\d+\.(png|jpg|jpeg)$', filename)
        if not match:
            video_groups["__unknown__"].append(filename)
            continue
        video_id = match.group(1)
        video_groups[video_id].append(filename)

    sampled_files = []

    if stride is not None and stride > 1:
        for video_id, files in video_groups.items():
            files_sorted = sorted(files)
            sampled = files_sorted[::stride]
            sampled_files.extend(sampled)
        return sorted(sampled_files)

    if (ratio is None or ratio >= 1.0) and max_per_video is None:
        return sorted(train_files)

    for video_id, files in video_groups.items():
        n_total = len(files)
        n_keep = n_total
        if ratio is not None and ratio < 1.0:
            n_keep = max(1, int(round(n_total * ratio)))
        if max_per_video is not None:
            n_keep = min(n_keep, max_per_video)
        n_keep = max(1, min(n_keep, n_total))

        indices = np.arange(n_total)
        np.random.shuffle(indices)
        keep_idxs = indices[:n_keep]

        for idx in keep_idxs:
            sampled_files.append(files[idx])

    return sorted(sampled_files)


class IMASegmentationDataset(Dataset):
    """IMA/IMV Semantic Segmentation Dataset"""
    
    def __init__(self, image_dir, mask_dir, image_height=512, image_width=512,
                 transform=None, is_training=True, image_files=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_height = image_height
        self.image_width = image_width
        self.transform = transform
        self.is_training = is_training
        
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
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        mask_path = os.path.join(self.mask_dir, img_name)
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Corresponding mask not found: {mask_path}")
        
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # Use mask as-is (no mapping needed)
        # Mask values: 0=Background, 1=IMA, 2=IMV, 3=Ureter, 4=HypogastricNerves, 5=Instruments
        
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        if not isinstance(mask, torch.Tensor):
            mask = torch.from_numpy(mask).long()
        
        return image, mask


def get_training_augmentation(cfg):
    """Training data augmentation"""
    if cfg.AUGMENTATION_PROB == 0.0:
        return get_validation_augmentation(cfg)
    
    return A.Compose([
        A.Resize(cfg.IMAGE_HEIGHT, cfg.IMAGE_WIDTH, interpolation=cv2.INTER_LINEAR),
        A.HorizontalFlip(p=cfg.AUG_HORIZONTAL_FLIP_PROB),
        A.VerticalFlip(p=cfg.AUG_VERTICAL_FLIP_PROB),
        A.RandomRotate90(p=cfg.AUG_ROTATE90_PROB),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=cfg.AUG_BRIGHTNESS_LIMIT, 
                                      contrast_limit=cfg.AUG_CONTRAST_LIMIT, p=1.0),
            A.RandomGamma(gamma_limit=cfg.AUG_GAMMA_LIMIT, p=1.0),
        ], p=cfg.AUGMENTATION_PROB),
        A.Normalize(mean=cfg.NORMALIZE_MEAN, std=cfg.NORMALIZE_STD),
        ToTensorV2(),
    ])


def get_validation_augmentation(cfg):
    """Validation data augmentation (only resize and normalize)"""
    return A.Compose([
        A.Resize(cfg.IMAGE_HEIGHT, cfg.IMAGE_WIDTH, interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=cfg.NORMALIZE_MEAN, std=cfg.NORMALIZE_STD),
        ToTensorV2(),
    ])


def create_random_split_dataloaders(cfg, fold_idx=None):
    """
    Create dataloaders with random split
    If USE_CROSS_VALIDATION=True and fold_idx is provided, use K-Fold
    Otherwise, use simple train/val split
    """
    full_dataset = IMASegmentationDataset(
        image_dir=cfg.IMAGE_DIR, mask_dir=cfg.MASK_DIR,
        image_height=cfg.IMAGE_HEIGHT, image_width=cfg.IMAGE_WIDTH,
        transform=None, is_training=True
    )
    
    all_indices = np.arange(len(full_dataset.image_files))
    
    if cfg.USE_CROSS_VALIDATION and fold_idx is not None:
        # K-Fold cross-validation
        kfold = KFold(n_splits=cfg.NUM_FOLDS, shuffle=True, random_state=cfg.RANDOM_SEED)
        cv_splits = list(kfold.split(all_indices))
        train_idx, val_idx = cv_splits[fold_idx]
        
        train_indices = all_indices[train_idx]
        val_indices = all_indices[val_idx]
        
        print(f"\nFold {fold_idx + 1}/{cfg.NUM_FOLDS}:")
    else:
        # Simple train/val split
        val_split_ratio = cfg.VAL_SPLIT_RATIO if hasattr(cfg, 'VAL_SPLIT_RATIO') else 0.2
        train_indices, val_indices = train_test_split(
            all_indices, test_size=val_split_ratio, 
            random_state=cfg.RANDOM_SEED, shuffle=True
        )
        print("\nSingle Train/Val Split:")
        print(f"  Split Ratio: {int((1-val_split_ratio)*100)}/{int(val_split_ratio*100)}")
    
    print(f"  Train samples: {len(train_indices)}")
    print(f"  Val samples: {len(val_indices)}")
    
    train_transform = get_training_augmentation(cfg)
    val_transform = get_validation_augmentation(cfg)
    
    train_dataset = IMASegmentationDataset(
        image_dir=cfg.IMAGE_DIR, mask_dir=cfg.MASK_DIR,
        image_height=cfg.IMAGE_HEIGHT, image_width=cfg.IMAGE_WIDTH,
        transform=train_transform, is_training=True
    )
    train_dataset.image_files = [full_dataset.image_files[i] for i in train_indices]
    
    val_dataset = IMASegmentationDataset(
        image_dir=cfg.IMAGE_DIR, mask_dir=cfg.MASK_DIR,
        image_height=cfg.IMAGE_HEIGHT, image_width=cfg.IMAGE_WIDTH,
        transform=val_transform, is_training=False
    )
    val_dataset.image_files = [full_dataset.image_files[i] for i in val_indices]
    
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY, drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY
    )
    
    return train_loader, val_loader


def create_video_based_dataloaders(cfg):
    """Create dataloaders with video-based train/val split"""
    val_videos = cfg.VAL_VIDEOS if hasattr(cfg, 'VAL_VIDEOS') else []
    train_videos = cfg.TRAIN_VIDEOS if hasattr(cfg, 'TRAIN_VIDEOS') else []
    
    # Get all image files
    all_image_files = sorted([
        f for f in os.listdir(cfg.IMAGE_DIR) 
        if f.endswith(('.png', '.jpg', '.jpeg'))
    ])
    
    if len(all_image_files) == 0:
        raise ValueError(f"No images found in {cfg.IMAGE_DIR}!")
    
    # Group by video ID
    video_groups = defaultdict(list)
    for filename in all_image_files:
        # Extract video ID: "Lap-AR-1-1_001640.png" -> "Lap-AR-1-1"
        match = re.match(r'^(.+?)_\d+\.(png|jpg|jpeg)$', filename)
        if match:
            video_id = match.group(1)
            video_groups[video_id].append(filename)
    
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
    
    for video_id in all_video_ids:
        if video_id in val_videos:
            val_files.extend(video_groups[video_id])
        elif len(train_videos) == 0 or video_id in train_videos:
            train_files.extend(video_groups[video_id])
    
    print("\n" + "-" * 80)
    print(f"Validation Videos: {val_videos}")
    print(f"Total Validation Frames: {len(val_files)} ({len(val_files)/len(all_image_files)*100:.1f}%)")
    print(f"\nTraining Frames: {len(train_files)} ({len(train_files)/len(all_image_files)*100:.1f}%)")
    print("=" * 80)
    
    orig_train_len = len(train_files)
    train_files = sample_train_files_by_video(train_files, cfg)
    print(f"Training Frames (after sampling):  {len(train_files)} "
          f"(ratio={getattr(cfg, 'FRAME_SAMPLING_RATIO', None)}, "
          f"max_per_video={getattr(cfg, 'MAX_TRAIN_FRAMES_PER_VIDEO', None)})")
    print("=" * 80)

    if len(train_files) == 0:
        raise ValueError("No training files! Check VAL_VIDEOS and TRAIN_VIDEOS configuration.")
    if len(val_files) == 0:
        raise ValueError("No validation files! Check VAL_VIDEOS configuration.")
    
    # Create datasets
    train_transform = get_training_augmentation(cfg)
    val_transform = get_validation_augmentation(cfg)
    
    train_dataset = IMASegmentationDataset(
        image_dir=cfg.IMAGE_DIR, mask_dir=cfg.MASK_DIR,
        image_height=cfg.IMAGE_HEIGHT, image_width=cfg.IMAGE_WIDTH,
        transform=train_transform, is_training=True,
        image_files=sorted(train_files)
    )
    
    val_dataset = IMASegmentationDataset(
        image_dir=cfg.IMAGE_DIR, mask_dir=cfg.MASK_DIR,
        image_height=cfg.IMAGE_HEIGHT, image_width=cfg.IMAGE_WIDTH,
        transform=val_transform, is_training=False,
        image_files=sorted(val_files)
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY, drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY
    )
    
    return train_loader, val_loader


# ============================================================================
# MODEL
# ============================================================================

def create_model(cfg):
    """Create segmentation model"""
    architecture = cfg.ARCHITECTURE.lower()
    
    if architecture == "deeplabv3plus" or architecture == "deeplabv3+":
        model = smp.DeepLabV3Plus(
            encoder_name=cfg.ENCODER, encoder_weights=cfg.ENCODER_WEIGHTS,
            in_channels=cfg.IN_CHANNELS, classes=cfg.NUM_CLASSES,
            activation=cfg.ACTIVATION
        )
    elif architecture == "unet":
        model = smp.Unet(
            encoder_name=cfg.ENCODER, encoder_weights=cfg.ENCODER_WEIGHTS,
            in_channels=cfg.IN_CHANNELS, classes=cfg.NUM_CLASSES,
            activation=cfg.ACTIVATION
        )
    elif architecture == "fpn":
        model = smp.FPN(
            encoder_name=cfg.ENCODER, encoder_weights=cfg.ENCODER_WEIGHTS,
            in_channels=cfg.IN_CHANNELS, classes=cfg.NUM_CLASSES,
            activation=cfg.ACTIVATION
        )
    else:
        raise ValueError(f"Unsupported architecture: {cfg.ARCHITECTURE}")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {cfg.ARCHITECTURE} with {cfg.ENCODER}")
    print(f"Total Parameters: {total_params:,}")
    
    return model


def get_optimizer(model, cfg):
    """Create optimizer"""
    if cfg.OPTIMIZER.lower() == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY
        )
    elif cfg.OPTIMIZER.lower() == "adam":
        return torch.optim.Adam(
            model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY
        )
    else:
        raise ValueError(f"Unsupported optimizer: {cfg.OPTIMIZER}")


def get_scheduler(optimizer, cfg):
    """Create learning rate scheduler"""
    if cfg.SCHEDULER is None or cfg.SCHEDULER.lower() == "none":
        return None
    
    if cfg.SCHEDULER.lower() == "cosineannealinglr":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.NUM_EPOCHS, eta_min=1e-6
        )
    elif cfg.SCHEDULER.lower() == "reducelronplateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
    else:
        raise ValueError(f"Unsupported scheduler: {cfg.SCHEDULER}")


# ============================================================================
# LOSSES
# ============================================================================

class DiceLoss(nn.Module):
    """Dice Loss for multi-class segmentation"""
    
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, predictions, targets):
        probs = F.softmax(predictions, dim=1)
        num_classes = predictions.shape[1]
        targets = targets.long()
        targets_one_hot = F.one_hot(targets, num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()
        
        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dims)
        cardinality = torch.sum(probs + targets_one_hot, dims)
        
        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_score.mean()


class CombinedLoss(nn.Module):
    """Combined Dice Loss + Cross Entropy Loss"""
    
    def __init__(self, dice_weight=0.5, ce_weight=0.5, smooth=1.0):
        super(CombinedLoss, self).__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.dice_loss = DiceLoss(smooth=smooth)
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(self, predictions, targets):
        targets = targets.long()
        dice = self.dice_loss(predictions, targets)
        ce = self.ce_loss(predictions, targets)
        total_loss = self.dice_weight * dice + self.ce_weight * ce
        
        return total_loss, {
            'total_loss': total_loss.item(),
            'dice_loss': dice.item(),
            'ce_loss': ce.item()
        }


def create_loss_function(cfg):
    """Create loss function"""
    return CombinedLoss(
        dice_weight=cfg.DICE_LOSS_WEIGHT,
        ce_weight=cfg.CE_LOSS_WEIGHT,
        smooth=cfg.DICE_SMOOTH
    )


# ============================================================================
# METRICS & UTILITIES
# ============================================================================

def calculate_dice(predictions, targets, num_classes):
    """Calculate Dice coefficient for each class"""
    dice_scores = []
    predictions = predictions.cpu().numpy()
    targets = targets.cpu().numpy()
    
    for cls in range(num_classes):
        pred_mask = (predictions == cls)
        true_mask = (targets == cls)
        intersection = np.logical_and(pred_mask, true_mask).sum()
        total = pred_mask.sum() + true_mask.sum()
        
        if total == 0:
            dice = float('nan')
        else:
            dice = (2.0 * intersection) / total
        dice_scores.append(dice)
    
    return np.array(dice_scores)


class MetricsTracker:
    """Track training and validation metrics"""
    
    def __init__(self, num_classes, class_names=None):
        self.num_classes = num_classes
        self.class_names = class_names or [f'Class_{i}' for i in range(num_classes)]
        self.reset()
    
    def reset(self):
        self.loss_sum = 0
        self.loss_count = 0
        self.dice_sum = np.zeros(self.num_classes)
        self.dice_count = np.zeros(self.num_classes)
    
    def update(self, predictions, targets, loss_value, batch_size=1):
        if len(predictions.shape) == 4:
            pred_labels = torch.argmax(predictions, dim=1)
        else:
            pred_labels = predictions
        
        self.loss_sum += loss_value * batch_size
        self.loss_count += batch_size
        
        dice = calculate_dice(pred_labels, targets, self.num_classes)
        for i in range(self.num_classes):
            if not np.isnan(dice[i]):
                self.dice_sum[i] += dice[i] * batch_size
                self.dice_count[i] += batch_size
    
    def get_metrics(self):
        metrics = {'loss': self.loss_sum / max(self.loss_count, 1)}
        
        dice_per_class = []
        for i in range(self.num_classes):
            if self.dice_count[i] > 0:
                dice_val = self.dice_sum[i] / self.dice_count[i]
                dice_per_class.append(dice_val)
                metrics[f'dice_{self.class_names[i]}'] = dice_val
            else:
                metrics[f'dice_{self.class_names[i]}'] = 0.0
        
        metrics['mean_dice'] = np.mean(dice_per_class) if dice_per_class else 0.0
        return metrics


def save_checkpoint(state, filename):
    """Save model checkpoint"""
    torch.save(state, filename)
    print(f"Checkpoint saved: {filename}")


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    """Load model checkpoint"""
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    start_epoch = checkpoint.get('epoch', 0) + 1
    best_metric = checkpoint.get('best_metric', 0.0)
    return start_epoch, best_metric


# ============================================================================
# TRAINING
# ============================================================================

class EarlyStopping:
    """Early stopping"""
    
    def __init__(self, patience=7, mode='max'):
        self.patience = patience
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif (self.mode == 'max' and score < self.best_score) or \
             (self.mode == 'min' and score > self.best_score):
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, 
                    metrics_tracker, use_amp=False):
    """Train for one epoch"""
    model.train()
    metrics_tracker.reset()
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
    for images, masks in pbar:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        
        if use_amp:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss, loss_dict = criterion(outputs, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss, loss_dict = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
        
        metrics_tracker.update(outputs.detach(), masks, loss.item(), images.size(0))
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    return metrics_tracker.get_metrics()


def validate(model, val_loader, criterion, device, epoch, metrics_tracker):
    """Validate model"""
    model.eval()
    metrics_tracker.reset()
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]')
        for images, masks in pbar:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss, _ = criterion(outputs, masks)
            metrics_tracker.update(outputs, masks, loss.item(), images.size(0))
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    return metrics_tracker.get_metrics()


def train_single_run(device, fold_idx=None):
    """
    Train a single run (either one fold or single train/val split)
    
    Args:
        device: Device to train on
        fold_idx: Fold index (None for single split, int for K-Fold)
    
    Returns:
        best_dice: Best validation Dice score
    """
    # Determine split mode
    split_mode = config.SPLIT_MODE.lower() if hasattr(config, 'SPLIT_MODE') else "random"
    
    if split_mode == "video":
        print(f"\n{'='*80}\nVideo-Based Split\n{'='*80}")
        train_loader, val_loader = create_video_based_dataloaders(config)
        run_name = "video_split"
    else:
        if fold_idx is not None:
            print(f"\n{'='*80}\nFold {fold_idx + 1}/{config.NUM_FOLDS}\n{'='*80}")
            run_name = f"fold{fold_idx+1}"
        else:
            print(f"\n{'='*80}\nSingle Train/Val Split\n{'='*80}")
            run_name = "single_split"
        train_loader, val_loader = create_random_split_dataloaders(config, fold_idx)
    
    # Model
    model = create_model(config).to(device)
    optimizer = get_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config)
    criterion = create_loss_function(config).to(device)
    
    # Trackers
    train_tracker = MetricsTracker(config.NUM_CLASSES, config.CLASS_NAMES)
    val_tracker = MetricsTracker(config.NUM_CLASSES, config.CLASS_NAMES)
    
    # Early stopping
    early_stopping = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE, mode='max') if config.EARLY_STOPPING else None
    
    # Training history
    history = {
        'train_loss': [], 'train_dice': [],
        'val_loss': [], 'val_dice': []
    }
    
    best_dice = 0.0
    best_val_metrics = {}
    
    # Training loop
    for epoch in range(config.NUM_EPOCHS):
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, 
            epoch + 1, train_tracker, use_amp=config.USE_AMP
        )
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device, epoch + 1, val_tracker)
        
        # Update scheduler
        if scheduler:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics['loss'])
            else:
                scheduler.step()
        
        # Print
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, Dice: {train_metrics['mean_dice']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Dice: {val_metrics['mean_dice']:.4f}")
        
        for cls_name in config.CLASS_NAMES:
            print(f"    {cls_name}: {val_metrics[f'dice_{cls_name}']:.4f}")
        
        # Save history
        history['train_loss'].append(train_metrics['loss'])
        history['train_dice'].append(train_metrics['mean_dice'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_dice'].append(val_metrics['mean_dice'])
        
        # Save best model
        if val_metrics['mean_dice'] > best_dice:
            best_dice = val_metrics['mean_dice']
            best_val_metrics = val_metrics
            checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f'{run_name}_best.pth')
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'best_metric': best_dice
            }, checkpoint_path)
        
        # Early stopping
        if early_stopping:
            early_stopping(val_metrics['mean_dice'])
            if early_stopping.early_stop:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    print(f"\nBest Dice: {best_dice:.4f}")
    return best_dice, best_val_metrics


def main():
    """Main training function"""
    print(f"{'='*80}\nSegmentation Training\n{'='*80}")
    
    # Set seed
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.RANDOM_SEED)
    
    device = config.DEVICE
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Determine training mode
    split_mode = config.SPLIT_MODE.lower() if hasattr(config, 'SPLIT_MODE') else "random"
    use_cv = config.USE_CROSS_VALIDATION if hasattr(config, 'USE_CROSS_VALIDATION') else True
    
    print(f"\nConfiguration:")
    print(f"  Split Mode: {split_mode}")
    
    if split_mode == "random":
        print(f"  Cross-Validation: {'Yes' if use_cv else 'No'}")
        if use_cv:
            print(f"  Number of Folds: {config.NUM_FOLDS}")
    elif split_mode == "video":
        print(f"  Validation Videos: {config.VAL_VIDEOS}")
    
    # Train
    results = []
    all_metrics = []
    
    if split_mode == "video" or not use_cv:
        # Single run (video-based or single random split)
        best_dice, best_metrics = train_single_run(device, fold_idx=None)
        results.append(best_dice)
        all_metrics.append(best_metrics)
    else:
        # K-Fold cross-validation
        for fold_idx in range(config.NUM_FOLDS):
            best_dice, best_metrics = train_single_run(device, fold_idx=fold_idx)
            results.append(best_dice)
            all_metrics.append(best_metrics)
    
    # Summary
    print(f"\n{'='*80}\nTraining Results\n{'='*80}")
    
    if len(results) > 1:
        # K-Fold results
        for idx, (dice, metrics) in enumerate(zip(results, all_metrics)):
            print(f"\nFold {idx + 1}: Mean Dice = {dice:.4f}")
            print(f"  Per-class Dice:")
            for cls_name in config.CLASS_NAMES:
                print(f"    {cls_name}: {metrics[f'dice_{cls_name}']:.4f}")
        
        print(f"\n{'='*80}")
        print(f"Overall Average Dice: {np.mean(results):.4f} ± {np.std(results):.4f}")
        print(f"Best Fold: Fold {np.argmax(results) + 1} (Dice = {max(results):.4f})")
        
        # Average per-class Dice across all folds
        print(f"\nAverage Per-Class Dice Across All Folds:")
        for cls_name in config.CLASS_NAMES:
            avg_dice = np.mean([m[f'dice_{cls_name}'] for m in all_metrics])
            std_dice = np.std([m[f'dice_{cls_name}'] for m in all_metrics])
            print(f"  {cls_name}: {avg_dice:.4f} ± {std_dice:.4f}")
    else:
        # Single run results
        print(f"\nBest Mean Dice: {results[0]:.4f}")
        print(f"\nPer-Class Dice:")
        for cls_name in config.CLASS_NAMES:
            print(f"  {cls_name}: {all_metrics[0][f'dice_{cls_name}']:.4f}")
    
    print(f"\n{'='*80}\nTraining Complete!\n{'='*80}")



if __name__ == "__main__":
    main()
