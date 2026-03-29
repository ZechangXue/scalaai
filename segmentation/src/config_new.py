"""
Configuration File for Segmentation Training
==============================================

HOW TO USE THIS FILE:
--------------------
1. Modify the parameters below to change training behavior
2. Run: python train.py
3. The model will be trained with your settings

COMMON MODIFICATIONS FOR JUNIOR TEAM MEMBERS:
---------------------------------------------
1. Change Model Architecture:
   - ARCHITECTURE: "DeepLabV3Plus", "Unet", or "FPN"
   - ENCODER: "timm-resnest269e", "resnet50", "efficientnet-b4", etc.
   - ENCODER_WEIGHTS: "imagenet" (recommended) or None

2. Adjust Training:
   - NUM_EPOCHS: Number of training epochs (e.g., 50, 100, 200)
   - BATCH_SIZE: Batch size (reduce if GPU memory error, e.g., 2, 4, 8)
   - LEARNING_RATE: Learning rate (e.g., 1e-3, 1e-4, 1e-5)
   
3. Cross-Validation:
   - NUM_FOLDS: Number of folds (e.g., 3, 5, 10)
   
4. Data Augmentation:
   - AUGMENTATION_PROB: 0.0 (no aug) to 1.0 (full aug)

IMPORTANT: Do NOT modify train.py unless instructed!
"""
# ================================================================
# Configuration File for DeepSurg IMA/IMV Segmentation Training
# ================================================================

import os
import torch

# ================================================================
# PATH CONFIGURATION
# ================================================================
IMAGE_DIR = "../data/images/"
MASK_DIR = "../data/masks/"
CHECKPOINT_DIR = "../checkpoints/"
LOG_DIR = "../logs/"
PRETRAINED_PATH = None  # Path to custom pretrained weights (optional)

# ================================================================
# MODEL CONFIGURATION
# ================================================================
# Supported ARCHITECTURE: "DeepLabV3Plus", "Unet", "FPN"
# Supported ENCODER: "timm-resnest269e", "resnet50", "efficientnet-b4", 
#                    "resnet101", "efficientnet-b7", etc.
# See: https://github.com/qubvel/segmentation_models.pytorch#encoders
ARCHITECTURE = "FPN"
ENCODER = "efficientnet-b4"
ENCODER_WEIGHTS = "imagenet"

IN_CHANNELS = 3  # RGB images
# Class configuration
# 0 = Background
# 1 = IMA
# 2 = IMV
# 3 = Ureter
# 4 = Hypogastric Nerves
# 5 = Instruments
NUM_CLASSES = 6
ACTIVATION = None  # None for training, 'softmax' for inference

# Class Names Configuration - Must match NUM_CLASSES and mask encoding
CLASS_NAMES = ['Background', 'IMA', 'IMV', 'Ureter', 'HypogastricNerves', 'Instruments']

# ================================================================
# TRAINING CONFIGURATION
# ================================================================
# Modify these to change training behavior
BATCH_SIZE = 4  # Reduce to 2 if GPU memory error
NUM_EPOCHS = 100  # Number of training epochs (e.g., 50, 100, 200)
LEARNING_RATE = 1e-4  # Learning rate (e.g., 1e-3, 1e-4, 1e-5)
WEIGHT_DECAY = 1e-5  # Weight decay for regularization

# Optimizer: "AdamW" (recommended) or "Adam"
OPTIMIZER = "AdamW"

# Scheduler: "CosineAnnealingLR" (recommended), "ReduceLROnPlateau", or "None"
SCHEDULER = "CosineAnnealingLR"

# Loss Function Weights (should sum to 1.0)
DICE_LOSS_WEIGHT = 0.5  # Dice loss weight
CE_LOSS_WEIGHT = 0.5    # Cross-entropy loss weight

# Loss Function Advanced Options
USE_FOCAL_LOSS = False  # Use Focal Loss instead of Cross Entropy
FOCAL_GAMMA = 2.0  # Focal Loss gamma parameter (only used if USE_FOCAL_LOSS=True)
LOSS_IGNORE_INDEX = None  # Class index to ignore in loss calculation
DICE_SMOOTH = 1.0  # Smoothing factor for Dice Loss

# Data Configuration
IMAGE_HEIGHT = 512
IMAGE_WIDTH = 512

RANDOM_SEED = 42
AUGMENTATION_PROB = 0.0  # No augmentation used in paper

# Data Augmentation Parameters (only used if AUGMENTATION_PROB > 0)
AUG_HORIZONTAL_FLIP_PROB = 0.5
AUG_VERTICAL_FLIP_PROB = 0.3
AUG_ROTATE90_PROB = 0.5
AUG_BRIGHTNESS_LIMIT = 0.2
AUG_CONTRAST_LIMIT = 0.2
AUG_GAMMA_LIMIT = (80, 120)
AUG_HUE_SHIFT_LIMIT = 10
AUG_SAT_SHIFT_LIMIT = 20
AUG_VAL_SHIFT_LIMIT = 20
AUG_BLUR_LIMIT = (3, 7)
AUG_NOISE_VAR_LIMIT = (10.0, 50.0)
AUG_ISO_NOISE_COLOR_SHIFT = (0.01, 0.05)
AUG_ISO_NOISE_INTENSITY = (0.1, 0.5)
AUG_ELASTIC_ALPHA = 1
AUG_ELASTIC_SIGMA = 50
AUG_ELASTIC_ALPHA_AFFINE = 50

# Normalization Parameters (ImageNet pretrained default)
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]

# ================================================================
# DATA SPLIT CONFIGURATION
# ================================================================
# Choose how to split your data:
# - "random": Random K-Fold cross-validation (may have data leakage)
# - "video": Split by video ID (better for generalization testing)

SPLIT_MODE = "random"  # "random" or "video"

# ================================================================
# RANDOM SPLIT CONFIGURATION (when SPLIT_MODE = "random")
# ================================================================
# Enable/disable cross-validation
USE_CROSS_VALIDATION = False  # Set to False for single train/val split

# Number of folds for K-Fold cross-validation (only used if USE_CROSS_VALIDATION = True)
NUM_FOLDS = 3  # Common values: 3, 5, 10

# Validation split ratio (only used if USE_CROSS_VALIDATION = False)
# This defines the percentage of data to use for validation
VAL_SPLIT_RATIO = 0.2  # 0.2 = 20% validation, 80% training

# ================================================================
# VIDEO-BASED SPLIT CONFIGURATION (when SPLIT_MODE = "video")
# ================================================================
# Specify which videos to use for validation (only used if SPLIT_MODE = "video")
# Run analyze_video_distribution.py to see which videos are best balanced
# Example: VAL_VIDEOS = ['Lap-AR-5'] or ['Lap-AR-5', 'Lap-AR6']
# Using Lap-AR-5 for testing, other three (Lap-AR-4, Lap-AR6, Lap-Ar-3) for training
VAL_VIDEOS = ['Lap-AR-5']  # Videos for validation (test set)

# Optional: Explicitly specify training videos (leave empty to use all non-validation videos)
# Example: TRAIN_VIDEOS = ['Lap-AR-1-1', 'Lap-AR-2', 'Lap-AR-4']
TRAIN_VIDEOS = ['Lap-AR-4', 'Lap-AR6', 'Lap-Ar-3']  # Training videos (only these 4 videos used)
# Alternative options:
# VAL_VIDEOS = ['Lap-AR6']  # Larger validation set
# VAL_VIDEOS = ['Lap-AR-5', 'Lap-AR6']  # Multiple videos for larger validation set

# Frame Sampling Configuration
# Set the maximum number of frames to use per video for training
# This helps prevent overfitting from too many similar consecutive frames
# Set to None to use all available frames
MAX_TRAIN_FRAMES_PER_VIDEO = None  # e.g., 100, 200, or None

# NEW: Proportion of frames to randomly sample per video for training
# e.g., 0.3 = randomly keep 30% frames from each video
# Set to None or 1.0 to disable proportional sampling
FRAME_SAMPLING_RATIO = None

# NEW: sample every N-th frame per video (e.g. 5 = keep 1 frame every 5 frames)
FRAME_SAMPLING_STRIDE = 3
# ================================================================
# DEVICE AND PERFORMANCE CONFIGURATION
# ================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 4  # Number of data loading workers
PIN_MEMORY = True if torch.cuda.is_available() else False

# Mixed Precision Training (faster, uses less GPU memory)
USE_AMP = True  # Set to False if you encounter issues

# ================================================================
# CHECKPOINT AND LOGGING CONFIGURATION
# ================================================================
# Checkpoint saving strategy:
# - Only the BEST model (highest validation Dice) is saved
# - Checkpoint is overwritten each time a better model is found
# - This saves disk space and keeps only the most useful model
SAVE_BEST_ONLY = True  # Always True (only save best model)

RESUME_TRAINING = False  # Set to True to resume from checkpoint
RESUME_CHECKPOINT_PATH = None  # Path to checkpoint for resuming

PRINT_FREQ = 10  # Print frequency during training
LOG_FILE = os.path.join(LOG_DIR, "training.log")
VALIDATION_FREQ = 1  # Validate every N epochs

# ================================================================
# EARLY STOPPING CONFIGURATION
# ================================================================
EARLY_STOPPING = True  # Stop training if no improvement
EARLY_STOPPING_PATIENCE = 15  # Number of epochs to wait before stopping

# ================================================================
# ADVANCED CONFIGURATION (Usually no need to modify)
# ================================================================
CLASS_WEIGHTS = None  # Class weights for imbalanced data (None = equal weights)

# Create Directories
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

