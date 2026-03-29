"""
Real-Time Video Segmentation Demo (Smooth Version)
Optimized for vascular segmentation with smooth boundaries
"""
import os
import sys
import time
import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

# Import project modules
sys.path.append('src')
import config
from model import create_model


def extract_frames_with_ffmpeg(video_path, output_dir, target_fps=15):
    """Extract frames from video using ffmpeg at specified frame rate"""
    print(f"Extracting frames with ffmpeg at {target_fps} FPS...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    output_pattern = os.path.join(output_dir, 'frame_%06d.png')
    
    extract_cmd = [
        'ffmpeg',
        '-i', video_path,
        '-vf', f'fps={target_fps}',
        '-qscale:v', '2',
        '-f', 'image2',
        output_pattern,
        '-y'
    ]
    
    result = subprocess.run(extract_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg extraction failed: {result.stderr.decode()}")
    
    import glob
    frame_files = sorted(glob.glob(os.path.join(output_dir, 'frame_*.png')))
    
    print(f"Extracted {len(frame_files)} frames at {target_fps} FPS")
    
    return frame_files, target_fps


def create_video_from_frames(frame_files, output_path, fps, width, height):
    """Create video from processed frames"""
    print(f"\nCreating output video...")
    
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        for frame_file in frame_files:
            f.write(f"file '{os.path.abspath(frame_file)}'\n")
            f.write(f"duration {1/fps}\n")
        if frame_files:
            f.write(f"file '{os.path.abspath(frame_files[-1])}'\n")
        list_file = f.name
    
    try:
        cmd = [
            'ffmpeg',
            '-f', 'concat',
            '-safe', '0',
            '-i', list_file,
            '-c:v', 'libx264',
            '-preset', 'medium',
            '-crf', '18',
            '-pix_fmt', 'yuv420p',
            '-r', str(fps),
            '-y',
            output_path
        ]
        
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        if result.returncode != 0:
            raise RuntimeError(f"Video creation failed: {result.stderr.decode()}")
        
        print(f"Video created: {output_path}")
        
    finally:
        os.unlink(list_file)


def smooth_mask_boundaries(mask, kernel_size=5):
    """
    Apply morphological operations to smooth mask boundaries
    Optimized for vascular segmentation
    
    Args:
        mask: Segmentation mask
        kernel_size: Kernel size for morphological operations
    
    Returns:
        smoothed_mask: Smoothed mask
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    smoothed_mask = mask.copy()
    
    # Process each class separately (except background)
    for class_id in range(1, mask.max() + 1):
        class_mask = (mask == class_id).astype(np.uint8)
        
        # Morphological closing to fill small holes
        class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_CLOSE, kernel)
        
        # Morphological opening to remove small noise
        class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_OPEN, kernel)
        
        smoothed_mask[class_mask == 1] = class_id
    
    return smoothed_mask


def create_soft_overlay(frame_bgr, colored_mask, alpha=0.4, blur_amount=5):
    """
    Create soft overlay with blurred edges for natural appearance
    
    Args:
        frame_bgr: Original frame
        colored_mask: Colored segmentation mask
        alpha: Mask transparency
        blur_amount: Gaussian blur kernel size
    
    Returns:
        blended: Soft blended result
    """
    # Apply slight Gaussian blur to mask edges for soft appearance
    if blur_amount > 0:
        colored_mask_float = colored_mask.astype(np.float32)
        colored_mask_blurred = cv2.GaussianBlur(colored_mask_float, (blur_amount, blur_amount), 0)
        colored_mask = colored_mask_blurred.astype(np.uint8)
    
    # Create smooth blend
    blended = cv2.addWeighted(frame_bgr, 1 - alpha, colored_mask, alpha, 0)
    
    return blended


def process_video(
    input_video_path,
    output_video_path,
    model,
    device,
    use_half_precision=True,
    temporal_smoothing=True,
    smoothing_alpha=0.6,  # Higher for blood vessel
    stability_threshold=0.01,  # Moderate
    save_sample_frames=True,
    sample_frames_dir='demo_frames',
    target_fps=15,  # Higher FPS for smoother playback
    smooth_boundaries=True,  # Morphological smoothing
    soft_overlay=True,  # Soft edge blending
    overlay_alpha=0.30  # Lower for more subtle effect
):
    """
    Process video with optimizations for vascular segmentation
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        input_frames_dir = os.path.join(temp_dir, 'input_frames')
        output_frames_dir = os.path.join(temp_dir, 'output_frames')
        os.makedirs(output_frames_dir, exist_ok=True)
        
        # Extract frames
        frame_files, fps = extract_frames_with_ffmpeg(input_video_path, input_frames_dir, target_fps)
        total_frames = len(frame_files)
        
        print(f"\nVideo Properties:")
        print(f"  Total Frames: {total_frames}")
        print(f"  FPS: {fps}")
        print(f"  Duration: {total_frames/fps:.2f} seconds")
        print(f"  Boundary Smoothing: {'Enabled' if smooth_boundaries else 'Disabled'}")
        print(f"  Soft Overlay: {'Enabled' if soft_overlay else 'Disabled'}")
        
        # Setup preprocessing
        transform = A.Compose([
            A.Resize(config.IMAGE_HEIGHT, config.IMAGE_WIDTH),
            A.Normalize(mean=config.NORMALIZE_MEAN, std=config.NORMALIZE_STD),
            ToTensorV2(),
        ])
        
        # Color mapping (BGR format for OpenCV)
        # Professional Medical Style: Dark Red + Deep Blue
        colors = np.array([
            [0, 0, 0],         # Background - Black
            [60, 60, 180],     # IMA - Dark Red (more subtle)
            [180, 60, 60],     # IMV - Deep Blue (good contrast)
        ], dtype=np.uint8)
        
        # Temporal state
        prev_mask = None
        
        # Create sample frames directory
        if save_sample_frames:
            os.makedirs(sample_frames_dir, exist_ok=True)
            sample_interval = max(1, total_frames // 10)
        
        # Process frames
        print(f"\nProcessing frames...")
        
        inference_times = []
        processed_frame_files = []
        
        for idx, frame_file in enumerate(tqdm(frame_files, desc="Processing")):
            # Read frame
            frame_bgr = cv2.imread(frame_file)
            if frame_bgr is None:
                print(f"Warning: Cannot read {frame_file}")
                continue
            
            original_size = frame_bgr.shape[:2]
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            
            # Preprocess
            transformed = transform(image=frame_rgb)
            tensor = transformed['image'].unsqueeze(0)
            
            if use_half_precision:
                tensor = tensor.half()
            
            tensor = tensor.to(device)
            
            # Inference
            inf_start = time.time()
            with torch.no_grad():
                if use_half_precision:
                    with torch.cuda.amp.autocast():
                        output = model(tensor)
                else:
                    output = model(tensor)
                
                mask = torch.argmax(output, dim=1).cpu().numpy()[0]
            
            inf_time = time.time() - inf_start
            inference_times.append(inf_time)
            
            # Temporal smoothing
            if temporal_smoothing and prev_mask is not None:
                diff_ratio = np.sum(mask != prev_mask) / mask.size
                
                if diff_ratio < stability_threshold:
                    mask = prev_mask
                else:
                    # Weighted smoothing
                    num_classes = len(colors)
                    prev_onehot = np.eye(num_classes)[prev_mask]
                    curr_onehot = np.eye(num_classes)[mask]
                    blended = smoothing_alpha * prev_onehot + (1 - smoothing_alpha) * curr_onehot
                    mask = np.argmax(blended, axis=-1).astype(np.uint8)
            
            prev_mask = mask
            
            # Apply boundary smoothing for vascular structures
            if smooth_boundaries:
                mask = smooth_mask_boundaries(mask, kernel_size=5)
            
            # Create visualization
            mask_resized = cv2.resize(mask, (original_size[1], original_size[0]), 
                                     interpolation=cv2.INTER_LINEAR)  # Use LINEAR for smoother edges
            
            # Re-threshold after interpolation
            mask_resized = mask_resized.round().astype(np.uint8)
            
            colored_mask = colors[mask_resized]
            
            # Create soft overlay with blurred edges
            if soft_overlay:
                blended = create_soft_overlay(frame_bgr, colored_mask, alpha=overlay_alpha, blur_amount=5)
            else:
                blended = cv2.addWeighted(frame_bgr, 1 - overlay_alpha, colored_mask, overlay_alpha, 0)
            
            # Add text overlay
            overlay = blended.copy()
            cv2.rectangle(overlay, (10, 10), (450, 100), (0, 0, 0), -1)
            blended = cv2.addWeighted(overlay, 0.6, blended, 0.4, 0)
            
            cv2.putText(blended, 'DeepSurg - Vascular Segmentation', (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(blended, f'Frame: {idx+1}/{total_frames}', (20, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            if len(inference_times) > 0:
                avg_fps = 1.0 / np.mean(inference_times)
                cv2.putText(blended, f'Inference FPS: {avg_fps:.1f}', (200, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Save processed frame
            output_frame_file = os.path.join(output_frames_dir, f'frame_{idx:06d}.png')
            cv2.imwrite(output_frame_file, blended)
            processed_frame_files.append(output_frame_file)
            
            # Save sample frame
            if save_sample_frames and idx % sample_interval == 0:
                sample_path = os.path.join(sample_frames_dir, f'frame_{idx:06d}.png')
                cv2.imwrite(sample_path, blended)
        
        # Create output video
        if processed_frame_files:
            h, w = cv2.imread(processed_frame_files[0]).shape[:2]
            create_video_from_frames(processed_frame_files, output_video_path, fps, w, h)
        
        # Print summary
        print("\n" + "="*80)
        print("Processing Complete!")
        print("="*80)
        print(f"Frames Processed: {len(processed_frame_files)}/{total_frames}")
        if len(inference_times) > 0:
            avg_inf_time = np.mean(inference_times)
            avg_inf_fps = 1.0 / avg_inf_time
            print(f"Average Inference Time: {avg_inf_time*1000:.2f} ms")
            print(f"Average Inference FPS: {avg_inf_fps:.1f}")
        print(f"Output Video FPS: {fps}")
        print(f"Output: {output_video_path}")
        print("="*80)


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='Real-Time Video Segmentation (Smooth Version for Vascular Structures)'
    )
    parser.add_argument('--input', type=str, required=True, help='Input video file')
    parser.add_argument('--output', type=str, default=None, help='Output video file')
    parser.add_argument('--checkpoint', type=str, 
                       default='checkpoints/fold1_epoch_29_best.pth',
                       help='Model checkpoint')
    parser.add_argument('--no_temporal_smoothing', action='store_true',
                       help='Disable temporal smoothing')
    parser.add_argument('--smoothing_alpha', type=float, default=0.6,
                       help='Temporal smoothing alpha (default: 0.6 for vessels)')
    parser.add_argument('--stability_threshold', type=float, default=0.01,
                       help='Stability threshold (default: 0.01)')
    parser.add_argument('--no_half_precision', action='store_true',
                       help='Disable FP16')
    parser.add_argument('--save_sample_frames', action='store_true',
                       help='Save sample frames')
    parser.add_argument('--fps', type=int, default=15,
                       help='Target FPS for output video (default: 15 for smooth playback)')
    parser.add_argument('--no_boundary_smoothing', action='store_true',
                       help='Disable morphological boundary smoothing')
    parser.add_argument('--no_soft_overlay', action='store_true',
                       help='Disable soft edge blending')
    parser.add_argument('--overlay_alpha', type=float, default=0.30,
                       help='Overlay transparency (default: 0.30 for subtle effect)')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    
    args = parser.parse_args()
    
    # Generate output path
    if args.output is None:
        input_name = Path(args.input).stem
        output_dir = 'demo_outputs'
        os.makedirs(output_dir, exist_ok=True)
        args.output = os.path.join(output_dir, f"{input_name}_smooth_demo.mp4")
    
    print("="*80)
    print("Real-Time Video Segmentation (Smooth Version)")
    print("="*80)
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Target FPS: {args.fps}")
    print(f"Temporal Smoothing Alpha: {args.smoothing_alpha}")
    print(f"Boundary Smoothing: {not args.no_boundary_smoothing}")
    print(f"Soft Overlay: {not args.no_soft_overlay}")
    print("="*80)
    
    # Load model
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nLoading model on {device}...")
    
    model = create_model(config)
    model = model.to(device)
    
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    if not args.no_half_precision and device.type == 'cuda':
        model = model.half()
    
    print("Model loaded!")
    
    # Process video
    sample_frames_dir = os.path.join(
        os.path.dirname(args.output) or '.',
        'sample_frames'
    )
    
    process_video(
        input_video_path=args.input,
        output_video_path=args.output,
        model=model,
        device=device,
        use_half_precision=not args.no_half_precision,
        temporal_smoothing=not args.no_temporal_smoothing,
        smoothing_alpha=args.smoothing_alpha,
        stability_threshold=args.stability_threshold,
        save_sample_frames=args.save_sample_frames,
        sample_frames_dir=sample_frames_dir,
        target_fps=args.fps,
        smooth_boundaries=not args.no_boundary_smoothing,
        soft_overlay=not args.no_soft_overlay,
        overlay_alpha=args.overlay_alpha
    )


if __name__ == "__main__":
    main()

