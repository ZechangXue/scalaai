"""
Analyze data distribution in the dataset

This script analyzes:
1. Total number of frames
2. Number of unique surgical videos
3. Distribution of annotations (IMA, IMV, Left Ureter)
4. Per-video statistics
"""
import os
import cv2
import numpy as np
from collections import defaultdict
from pathlib import Path


def extract_video_name(filename):
    """
    Extract video name from filename
    Example: Lap-AR-1-1_001640.png -> Lap-AR-1-1
    """
    # Remove frame number and extension
    parts = filename.rsplit('_', 1)[0]
    return parts


def analyze_mask(mask_path):
    """
    Analyze a single mask and return which classes are present
    
    Returns:
        dict: {class_id: True/False}
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    unique_values = np.unique(mask)
    
    return {
        'ima': 1 in unique_values,
        'imv': 2 in unique_values,
        'left_ureter': 3 in unique_values
    }


def analyze_dataset(data_dir="data"):
    """
    Analyze the entire dataset
    """
    mask_dir = os.path.join(data_dir, "masks")
    
    if not os.path.exists(mask_dir):
        print(f"Error: Masks directory not found: {mask_dir}")
        return
    
    print("=" * 80)
    print("Dataset Analysis")
    print("=" * 80)
    print()
    
    # Get all mask files
    mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith('.png')])
    
    if not mask_files:
        print("No mask files found!")
        return
    
    # Statistics
    total_frames = len(mask_files)
    video_stats = defaultdict(lambda: {
        'frames': [],
        'ima_count': 0,
        'imv_count': 0,
        'left_ureter_count': 0
    })
    
    class_distribution = {
        'ima': 0,
        'imv': 0,
        'left_ureter': 0,
        'ima_only': 0,
        'imv_only': 0,
        'left_ureter_only': 0,
        'ima_imv': 0,
        'ima_left_ureter': 0,
        'imv_left_ureter': 0,
        'all_three': 0,
        'none': 0
    }
    
    print(f"Analyzing {total_frames} frames...")
    print()
    
    # Analyze each mask
    for mask_file in mask_files:
        mask_path = os.path.join(mask_dir, mask_file)
        video_name = extract_video_name(mask_file)
        
        # Analyze mask
        classes = analyze_mask(mask_path)
        
        # Update video statistics
        video_stats[video_name]['frames'].append(mask_file)
        if classes['ima']:
            video_stats[video_name]['ima_count'] += 1
            class_distribution['ima'] += 1
        if classes['imv']:
            video_stats[video_name]['imv_count'] += 1
            class_distribution['imv'] += 1
        if classes['left_ureter']:
            video_stats[video_name]['left_ureter_count'] += 1
            class_distribution['left_ureter'] += 1
        
        # Count combinations
        has_ima = classes['ima']
        has_imv = classes['imv']
        has_ureter = classes['left_ureter']
        
        if has_ima and has_imv and has_ureter:
            class_distribution['all_three'] += 1
        elif has_ima and has_imv:
            class_distribution['ima_imv'] += 1
        elif has_ima and has_ureter:
            class_distribution['ima_left_ureter'] += 1
        elif has_imv and has_ureter:
            class_distribution['imv_left_ureter'] += 1
        elif has_ima:
            class_distribution['ima_only'] += 1
        elif has_imv:
            class_distribution['imv_only'] += 1
        elif has_ureter:
            class_distribution['left_ureter_only'] += 1
        else:
            class_distribution['none'] += 1
    
    # Print overall statistics
    print("=" * 80)
    print("OVERALL STATISTICS")
    print("=" * 80)
    print(f"Total frames: {total_frames}")
    print(f"Total surgical videos: {len(video_stats)}")
    print()
    
    print("CLASS DISTRIBUTION:")
    print(f"  Frames with IMA:         {class_distribution['ima']:4d} ({class_distribution['ima']/total_frames*100:5.1f}%)")
    print(f"  Frames with IMV:         {class_distribution['imv']:4d} ({class_distribution['imv']/total_frames*100:5.1f}%)")
    print(f"  Frames with Left Ureter: {class_distribution['left_ureter']:4d} ({class_distribution['left_ureter']/total_frames*100:5.1f}%)")
    print()
    
    print("ANNOTATION COMBINATIONS:")
    print(f"  IMA only:                {class_distribution['ima_only']:4d} frames")
    print(f"  IMV only:                {class_distribution['imv_only']:4d} frames")
    print(f"  Left Ureter only:        {class_distribution['left_ureter_only']:4d} frames")
    print(f"  IMA + IMV:               {class_distribution['ima_imv']:4d} frames")
    print(f"  IMA + Left Ureter:       {class_distribution['ima_left_ureter']:4d} frames")
    print(f"  IMV + Left Ureter:       {class_distribution['imv_left_ureter']:4d} frames")
    print(f"  All three:               {class_distribution['all_three']:4d} frames")
    print(f"  None (empty):            {class_distribution['none']:4d} frames")
    print()
    
    # Print per-video statistics
    print("=" * 80)
    print("PER-VIDEO STATISTICS")
    print("=" * 80)
    print(f"{'Video Name':<20} {'Frames':>8} {'IMA':>8} {'IMV':>8} {'L.Ureter':>10}")
    print("-" * 80)
    
    # Sort videos by name
    sorted_videos = sorted(video_stats.items())
    
    for video_name, stats in sorted_videos:
        num_frames = len(stats['frames'])
        print(f"{video_name:<20} {num_frames:>8} {stats['ima_count']:>8} {stats['imv_count']:>8} {stats['left_ureter_count']:>10}")
    
    print("=" * 80)
    
    # Print some example filenames per video
    print()
    print("SAMPLE FRAMES PER VIDEO:")
    print("-" * 80)
    for video_name, stats in sorted_videos:
        sample_frames = stats['frames'][:3]  # Show first 3 frames
        print(f"\n{video_name}:")
        for frame in sample_frames:
            print(f"  - {frame}")
        if len(stats['frames']) > 3:
            print(f"  ... and {len(stats['frames']) - 3} more frames")
    
    print()
    print("=" * 80)
    print("Analysis Complete!")
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze dataset distribution')
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data',
        help='Data directory (default: data)'
    )
    
    args = parser.parse_args()
    
    analyze_dataset(args.data_dir)


