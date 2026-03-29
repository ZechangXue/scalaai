"""
Parse Labelbox exported ndjson file and generate training data

Features:
1. Read ndjson file
2. Download images
3. Generate masks from polygon annotations
4. Save to data folder
"""
import json
import os
import urllib.request
import cv2
import numpy as np
from tqdm import tqdm
from pathlib import Path


def download_image(url, save_path):
    """
    Download image from URL
    
    Args:
        url: Image URL
        save_path: Save path
    """
    try:
        urllib.request.urlretrieve(url, save_path)
        return True
    except Exception as e:
        print(f"Download failed: {e}")
        return False


def create_mask_from_polygons(annotations, height, width):
    """
    Create mask from polygon annotations
    
    Args:
        annotations: List of annotation objects
        height: Image height
        width: Image width
    
    Returns:
        mask: Mask array (H, W)
              0 = background
              1 = IMA
              2 = IMV
              3 = left_ureter
              4 = hypogastric_nerves
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    
    for obj in annotations:
        # Get class and polygon
        class_name = obj.get('name', '').upper()
        class_value_str = obj.get('value', '').upper()  # Also check value field
        polygon = obj.get('polygon', [])
        
        if not polygon:
            continue
        
        # Determine class value (check both name and value fields)
        if class_name == 'IMA' or class_value_str == 'IMA':
            class_value = 1
        elif class_name == 'IMV' or class_value_str == 'IMV':
            class_value = 2
        elif 'LEFT' in class_name or 'LEFT' in class_value_str or 'URETER' in class_name or 'URETER' in class_value_str:
            class_value = 3
        # Hypogastric Nerves
        elif 'HYPOGASTRIC' in class_name or 'HYPOGASTRIC' in class_value_str:
            # Hypogastric Nerves
            class_value = 4
        else:
            # Print unrecognized class
            print(f"Unrecognized class: name='{class_name}', value='{class_value_str}'")
            continue
        
        # Convert polygon coordinates
        points = np.array([[int(p['x']), int(p['y'])] for p in polygon], dtype=np.int32)
        
        # Draw filled polygon on mask
        cv2.fillPoly(mask, [points], class_value)
    
    return mask


def create_colored_mask(mask):
    """
    Create colored visualization of mask
    
    Args:
        mask: Grayscale mask (H, W)
    
    Returns:
        colored_mask: RGB colored mask (H, W, 3)
    """
    h, w = mask.shape
    colored_mask = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Define colors for each class (BGR format)
    colors = {
        0: [0, 0, 0],        # Background: Black
        1: [0, 0, 255],      # IMA: Red
        2: [0, 255, 0],      # IMV: Green
        3: [255, 0, 0],      # Left Ureter: Blue
        4: [0, 255, 255],    # Hypogastric Nerves: Yellow
    }
    
    for class_id, color in colors.items():
        colored_mask[mask == class_id] = color
    
    return colored_mask


def create_visual_overlay(image, mask, alpha=0.5):
    """
    Create visualization by overlaying colored mask on image
    
    Args:
        image: Original image (H, W, 3)
        mask: Grayscale mask (H, W)
        alpha: Transparency of overlay (0-1)
    
    Returns:
        overlay: Image with colored mask overlay (H, W, 3)
    """
    colored_mask = create_colored_mask(mask)
    
    # Blend image with colored mask
    overlay = image.copy()
    
    # Only overlay non-background pixels
    mask_regions = mask > 0
    overlay[mask_regions] = cv2.addWeighted(
        image[mask_regions], 1 - alpha,
        colored_mask[mask_regions], alpha,
        0
    )
    
    return overlay


def parse_ndjson_file(ndjson_path, output_dir="data", download_images=True):
    """
    Parse ndjson file and generate dataset
    
    Args:
        ndjson_path: ndjson file path
        output_dir: Output directory
        download_images: Whether to download images (if False, only generate masks)
    """
    # Create output directories
    image_dir = os.path.join(output_dir, "images")
    mask_dir = os.path.join(output_dir, "masks")
    mask_colored_dir = os.path.join(output_dir, "masks_colored")
    mask_visual_dir = os.path.join(output_dir, "masks_visual")
    
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(mask_colored_dir, exist_ok=True)
    os.makedirs(mask_visual_dir, exist_ok=True)
    
    print("=" * 80)
    print("Parsing Labelbox Data")
    print("=" * 80)
    print(f"Input file: {ndjson_path}")
    print(f"Output directory: {output_dir}")
    print(f"  - Images: {image_dir}")
    print(f"  - Masks: {mask_dir}")
    print(f"  - Masks (colored): {mask_colored_dir}")
    print(f"  - Masks (visual): {mask_visual_dir}")
    print()
    
    # Read and parse ndjson file
    total_count = 0
    success_count = 0
    skip_count = 0
    error_count = 0
    
    with open(ndjson_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"Total {len(lines)} records")
    print()
    
    for line in tqdm(lines, desc="Processing data"):
        total_count += 1
        
        try:
            data = json.loads(line)
            
            # Extract basic information
            external_id = data['data_row']['external_id']
            image_url = data['data_row']['row_data']
            height = data['media_attributes']['height']
            width = data['media_attributes']['width']
            
            # Check if annotations exist
            projects = data.get('projects', {})
            if not projects:
                skip_count += 1
                continue
            
            # Get annotations from first project
            project_key = list(projects.keys())[0]
            project_data = projects[project_key]
            labels = project_data.get('labels', [])
            
            if not labels:
                skip_count += 1
                continue
            
            # Get annotation objects from first label
            label = labels[0]
            annotations = label.get('annotations', {})
            objects = annotations.get('objects', [])
            
            if not objects:
                skip_count += 1
                continue
            
            # File paths
            image_path = os.path.join(image_dir, external_id)
            mask_path = os.path.join(mask_dir, external_id)
            mask_colored_path = os.path.join(mask_colored_dir, external_id)
            mask_visual_path = os.path.join(mask_visual_dir, external_id)
            
            # Download image (if needed and doesn't exist)
            if download_images:
                if not os.path.exists(image_path):
                    if not download_image(image_url, image_path):
                        error_count += 1
                        continue
            
            # Read image for visualization
            image = cv2.imread(image_path)
            if image is None:
                error_count += 1
                continue
            
            # Generate mask
            mask = create_mask_from_polygons(objects, height, width)
            
            # Save mask (grayscale)
            cv2.imwrite(mask_path, mask)
            
            # Generate and save colored mask
            colored_mask = create_colored_mask(mask)
            cv2.imwrite(mask_colored_path, colored_mask)
            
            # Generate and save visual overlay
            visual_overlay = create_visual_overlay(image, mask, alpha=0.4)
            cv2.imwrite(mask_visual_path, visual_overlay)
            
            success_count += 1
            
        except Exception as e:
            print(f"\nError: Failed to process record - {e}")
            error_count += 1
            continue
    
    # Statistics
    print("\n" + "=" * 80)
    print("Processing Complete")
    print("=" * 80)
    print(f"Total records: {total_count}")
    print(f"Successfully processed: {success_count}")
    print(f"Skipped (no annotations): {skip_count}")
    print(f"Errors: {error_count}")
    print()
    print(f"Output saved to:")
    print(f"  - Images: {image_dir}")
    print(f"  - Masks: {mask_dir}")
    print(f"  - Masks (colored): {mask_colored_dir}")
    print(f"  - Masks (visual): {mask_visual_dir}")
    print("=" * 80)
    
    # Verify data
    print("\nVerifying generated data...")
    image_files = [f for f in os.listdir(image_dir) if f.endswith('.png')]
    mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.png')]
    
    print(f"Image count: {len(image_files)}")
    print(f"Mask count: {len(mask_files)}")
    
    # Check mask values
    if mask_files:
        sample_mask = cv2.imread(os.path.join(mask_dir, mask_files[0]), cv2.IMREAD_GRAYSCALE)
        unique_values = np.unique(sample_mask)
        print(f"Unique values in masks: {unique_values}")
        
        # Count class distribution
        total_pixels = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
        for mask_file in mask_files[:10]:  # Sample 10
            mask = cv2.imread(os.path.join(mask_dir, mask_file), cv2.IMREAD_GRAYSCALE)
            unique, counts = np.unique(mask, return_counts=True)
            for cls, count in zip(unique, counts):
                if cls in total_pixels:
                    total_pixels[cls] += count
        
        total = sum(total_pixels.values())
        if total > 0:
            print(f"\nClass Distribution (sampled 10 masks):")
            print(f"  Background (0): {total_pixels[0]:,} pixels ({total_pixels[0]/total*100:.2f}%)")
            print(f"  IMA  (1): {total_pixels[1]:,} pixels ({total_pixels[1]/total*100:.2f}%)")
            print(f"  IMV  (2): {total_pixels[2]:,} pixels ({total_pixels[2]/total*100:.2f}%)")
            print(f"  Left Ureter (3): {total_pixels[3]:,} pixels ({total_pixels[3]/total*100:.2f}%)")
            print(f"  Hypogastric Nerves (4): {total_pixels[4]:,} pixels ({total_pixels[4]/total*100:.2f}%)")


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Parse Labelbox exported ndjson file')
    parser.add_argument(
        '--input',
        type=str,
        default='Export  project - DS-AR-Lap - 10_15_2025.ndjson',
        help='Input ndjson file path'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data',
        help='Output directory'
    )
    parser.add_argument(
        '--no-download',
        action='store_true',
        help='Do not download images, only generate masks'
    )
    
    args = parser.parse_args()
    
    # Check input file
    if not os.path.exists(args.input):
        print(f"Error: File not found {args.input}")
        return
    
    # Parse data
    parse_ndjson_file(
        args.input,
        args.output,
        download_images=not args.no_download
    )
    
    print("\nNext step: Run python verify_data.py to verify data")


if __name__ == "__main__":
    main()
