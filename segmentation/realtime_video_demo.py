"""
Real-Time Video Segmentation Demo
Uses FFmpeg for reliable frame extraction and processing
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


def extract_frames_with_ffmpeg(video_path, output_dir, target_fps=10):
    """
    Extract frames from video using ffmpeg at specified frame rate
    
    Args:
        video_path: Input video path
        output_dir: Directory to save frames
        target_fps: Target frame rate (default: 10 fps for stable annotation)
    
    Returns:
        frame_files: List of frame file paths
        fps: Target FPS
        original_fps: Original video FPS
        frame_indices: List of original video frame indices corresponding to extracted frames
    """
    print(f"Extracting frames with ffmpeg at {target_fps} FPS...")
    
    # Get original video FPS
    import cv2
    cap = cv2.VideoCapture(video_path)
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    print(f"Original video FPS: {original_fps:.2f}, Total frames: {total_frames}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract frames at target FPS
    output_pattern = os.path.join(output_dir, 'frame_%06d.png')
    
    extract_cmd = [
        'ffmpeg',
        '-i', video_path,
        '-vf', f'fps={target_fps}',  # Sample at target FPS
        '-qscale:v', '2',  # High quality
        '-f', 'image2',
        output_pattern,
        '-y'
    ]
    
    result = subprocess.run(
        extract_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg extraction failed: {result.stderr.decode()}")
    
    # Get list of extracted frames
    import glob
    frame_files = sorted(glob.glob(os.path.join(output_dir, 'frame_*.png')))
    
    # Calculate original frame indices for each extracted frame
    # If target_fps=1, we extract 1 frame per second
    # Original frame index = second * original_fps
    frame_indices = []
    for i, frame_file in enumerate(frame_files):
        # Calculate which second this frame represents
        second = i / target_fps
        # Calculate corresponding original frame index
        original_frame_idx = int(second * original_fps)
        frame_indices.append(original_frame_idx)
    
    print(f"Extracted {len(frame_files)} frames at {target_fps} FPS")
    print(f"Frame indices range: {min(frame_indices)} to {max(frame_indices)}")
    
    return frame_files, target_fps, original_fps, frame_indices


def create_video_from_frames(frame_files, output_path, fps, width, height):
    """
    Create video from processed frames
    
    Args:
        frame_files: List of frame file paths
        output_path: Output video path
        fps: Video FPS
        width: Video width
        height: Video height
    """
    print(f"\nCreating output video...")
    
    # Create temporary file list
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        for frame_file in frame_files:
            f.write(f"file '{os.path.abspath(frame_file)}'\n")
            f.write(f"duration {1/fps}\n")
        # Add last frame again for proper duration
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
        
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"Video creation failed: {result.stderr.decode()}")
        
        print(f"Video created: {output_path}")
        
    finally:
        os.unlink(list_file)


def process_video(
    input_video_path,
    output_video_path,
    model,
    device,
    use_half_precision=True,
    temporal_smoothing=True,
    smoothing_alpha=0.3,
    stability_threshold=0.005,
    save_sample_frames=True,
    sample_frames_dir='demo_frames',
    target_fps=10
):
    """
    Process video using ffmpeg for frame extraction
    
    Args:
        target_fps: Target frame rate (default: 10 fps for stable, smooth annotation)
    """
    # Create temporary directory for frames
    with tempfile.TemporaryDirectory() as temp_dir:
        input_frames_dir = os.path.join(temp_dir, 'input_frames')
        output_frames_dir = os.path.join(temp_dir, 'output_frames')
        os.makedirs(output_frames_dir, exist_ok=True)
        
        # Extract frames at target FPS
        frame_files, fps, original_fps, frame_indices = extract_frames_with_ffmpeg(input_video_path, input_frames_dir, target_fps)
        total_frames = len(frame_files)
        
        print(f"\nVideo Properties:")
        print(f"  Total Extracted Frames: {total_frames}")
        print(f"  Target FPS: {fps}")
        print(f"  Original FPS: {original_fps:.2f}")
        print(f"  Duration: {total_frames/fps:.2f} seconds")
        
        # Setup preprocessing
        transform = A.Compose([
            A.Resize(config.IMAGE_HEIGHT, config.IMAGE_WIDTH),
            A.Normalize(mean=config.NORMALIZE_MEAN, std=config.NORMALIZE_STD),
            ToTensorV2(),
        ])
        
        # Color mapping (BGR format for OpenCV)
        # Standard colors matching masks_visual
        colors = np.array([
            [0, 0, 0],         # Background - Black
            [0, 0, 255],       # IMA - Red (BGR)
            [0, 255, 0],       # IMV - Green (BGR)
            [255, 0, 0],       # Ureter - Blue (BGR)
        ], dtype=np.uint8)
        
        # Temporal state
        prev_mask = None
        
        # Create sample frames directory
        if save_sample_frames:
            os.makedirs(sample_frames_dir, exist_ok=True)
            # 如果target_fps=1（每秒1帧），保存所有处理的frame
            # 否则，只保存10%的frame作为sample
            if target_fps == 1:
                sample_interval = 1  # 保存所有frame
            else:
                sample_interval = max(1, total_frames // 10)  # 只保存10%的frame
        
        # Process frames
        print(f"\nProcessing frames...")
        
        inference_times = []
        processed_frame_files = []
        
        # Storage for predictions (for LLM module)
        predictions_data = {}
        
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
            
            # Store prediction for LLM module (before resizing)
            # Use original video frame index as key
            original_frame_idx = frame_indices[idx]
            predictions_data[original_frame_idx] = mask.copy()
            
            # Create visualization
            mask_resized = cv2.resize(mask, (original_size[1], original_size[0]), 
                                     interpolation=cv2.INTER_NEAREST)
            colored_mask = colors[mask_resized]
            # Reduced opacity for more subtle effect: 70% original + 30% mask
            blended = cv2.addWeighted(frame_bgr, 0.7, colored_mask, 0.3, 0)
            
            # Add vessel labels with arrows (IMA=1, IMV=2, Ureter=3)
            for class_id in [1, 2, 3]:
                class_mask = (mask_resized == class_id)
                if class_mask.sum() > 100:  # Only if vessel is visible
                    # Calculate centroid (like instrument tracking)
                    ys, xs = np.where(class_mask)
                    if len(xs) > 0 and len(ys) > 0:
                        cx = int(xs.mean())
                        cy = int(ys.mean())
                        
                        # Arrow pointing to centroid from above
                        arrow_start = (cx, cy - 60)
                        arrow_end = (cx, cy - 20)
                        
                        # Color and label
                        if class_id == 1:  # IMA
                            color = (0, 255, 0)  # Green
                            label = "IMA"
                        elif class_id == 2:  # IMV
                            color = (0, 0, 255)  # Red
                            label = "IMV"
                        else:  # Ureter (class_id == 3)
                            color = (255, 0, 0)  # Blue
                            label = "Ureter"
                        
                        # Draw arrow and text
                        cv2.arrowedLine(blended, arrow_start, arrow_end, color, 2, tipLength=0.4)
                        cv2.putText(blended, label, (cx - 20, cy - 65),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Add text overlay
            overlay = blended.copy()
            cv2.rectangle(overlay, (10, 10), (450, 100), (0, 0, 0), -1)
            blended = cv2.addWeighted(overlay, 0.6, blended, 0.4, 0)
            
            cv2.putText(blended, 'DeepSurg - Real-Time Segmentation', (20, 40),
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
        
        # Save predictions for LLM module
        video_output_dir = os.path.dirname(output_video_path)
        predictions_output_dir = os.path.join(video_output_dir, 'vessel_predictions')
        os.makedirs(predictions_output_dir, exist_ok=True)
        predictions_file = os.path.join(predictions_output_dir, 'predictions.npz')
        
        print(f"\nSaving vessel predictions for LLM module...")
        # 使用配置中的 CLASS_NAMES，确保包含所有类别（包括 Ureter）
        from src.config import CLASS_NAMES
        np.savez_compressed(
            predictions_file,
            predictions=predictions_data,
            fps=original_fps,  # Save original FPS for proper frame index calculation
            target_fps=fps,  # Save target FPS used for extraction
            video_name=os.path.basename(input_video_path),
            class_names=CLASS_NAMES  # 使用配置中的类别名称，包含 Ureter
        )
        print(f"Predictions saved: {predictions_file}")
        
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
        description='Real-Time Video Segmentation for IMA/IMV Detection'
    )
    parser.add_argument('--input', type=str, required=True, help='Input video file')
    parser.add_argument('--output', type=str, default=None, help='Output video file')
    parser.add_argument('--checkpoint', type=str, 
                       default='checkpoints/fold1_epoch_52_best.pth',
                       help='Model checkpoint')
    parser.add_argument('--no_temporal_smoothing', action='store_true',
                       help='Disable temporal smoothing')
    parser.add_argument('--smoothing_alpha', type=float, default=0.3,
                       help='Temporal smoothing alpha')
    parser.add_argument('--stability_threshold', type=float, default=0.005,
                       help='Stability threshold')
    parser.add_argument('--no_half_precision', action='store_true',
                       help='Disable FP16')
    parser.add_argument('--save_sample_frames', action='store_true',
                       help='Save sample frames')
    parser.add_argument('--fps', type=int, default=1,
                       help='Target FPS for output video (default: 1 for 1 frame per second)')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    
    args = parser.parse_args()
    
    # Generate output path
    if args.output is None:
        input_name = Path(args.input).stem
        output_dir = 'demo_outputs'
        os.makedirs(output_dir, exist_ok=True)
        args.output = os.path.join(output_dir, f"{input_name}_demo.mp4")
    
    print("="*80)
    print("Real-Time Video Segmentation Demo")
    print("="*80)
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Target FPS: {args.fps} (for stable annotation)")
    print("="*80)
    
    # Load model
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nLoading model on {device}...")
    
    model = create_model(config)
    model = model.to(device)
    
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    # 处理不同格式的 checkpoint
    if 'state_dict' in checkpoint:
        # PyTorch Lightning checkpoint
        model.load_state_dict(checkpoint['state_dict'], strict=False)
    elif 'model_state_dict' in checkpoint:
        # 标准 PyTorch checkpoint
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        # 直接是 state_dict
        model.load_state_dict(checkpoint, strict=False)
    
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
        target_fps=args.fps
    )


if __name__ == "__main__":
    main()


