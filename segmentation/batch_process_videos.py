"""
Batch Process Multiple Videos
Process all video segments in the video/ folder and generate annotated demo videos
"""
import os
import glob
import subprocess
import sys
from pathlib import Path


def process_video(video_path, checkpoint_path, output_dir):
    """
    Process a single video
    
    Args:
        video_path: Path to input video
        checkpoint_path: Path to model checkpoint
        output_dir: Output directory
    
    Returns:
        success: Whether processing was successful
    """
    video_name = Path(video_path).stem
    output_path = os.path.join(output_dir, f"{video_name}_demo.mp4")
    
    print("\n" + "="*80)
    print(f"Processing: {video_name}")
    print("="*80)
    
    cmd = [
        sys.executable,
        'realtime_video_demo.py',
        '--input', video_path,
        '--output', output_path,
        '--checkpoint', checkpoint_path,
        '--fps', '10',  # 10 FPS for stable annotation
        '--save_sample_frames'
    ]
    
    try:
        result = subprocess.run(cmd, check=True)
        print(f"\nSuccess: {video_name}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\nError processing {video_name}: {e}")
        return False


def main():
    """Main function"""
    # Configuration
    video_dir = "video"
    checkpoint_path = "checkpoints/fold1_epoch_29_best.pth"
    output_dir = "demo_outputs"
    
    # Check if video directory exists
    if not os.path.exists(video_dir):
        print(f"Error: Video directory not found: {video_dir}")
        return
    
    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all video files (use set to remove duplicates on Windows)
    video_extensions = ['*.mp4', '*.mov', '*.avi']
    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(video_dir, ext)))
    
    # Remove duplicates (Windows is case-insensitive)
    video_files = list(set(video_files))
    
    if not video_files:
        print(f"No video files found in {video_dir}/")
        return
    
    video_files.sort()
    
    print("="*80)
    print("Batch Video Processing")
    print("="*80)
    print(f"Video Directory: {video_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Found {len(video_files)} video(s) to process")
    print("="*80)
    
    # List videos
    print("\nVideos to process:")
    for i, video in enumerate(video_files, 1):
        print(f"  {i}. {os.path.basename(video)}")
    
    # Process each video
    success_count = 0
    failed_count = 0
    
    for i, video_path in enumerate(video_files, 1):
        print(f"\n\n{'='*80}")
        print(f"Video {i}/{len(video_files)}")
        print(f"{'='*80}")
        
        if process_video(video_path, checkpoint_path, output_dir):
            success_count += 1
        else:
            failed_count += 1
    
    # Summary
    print("\n\n" + "="*80)
    print("Batch Processing Complete!")
    print("="*80)
    print(f"Total Videos: {len(video_files)}")
    print(f"Successful: {success_count}")
    print(f"Failed: {failed_count}")
    print(f"\nAll demo videos saved to: {output_dir}/")
    print("="*80)


if __name__ == "__main__":
    main()

