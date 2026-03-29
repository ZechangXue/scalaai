"""
Extract Frames from Demo Video for AI Review
Extract first N frames from annotated demo video for quality review
"""
import os
import glob
import cv2
from pathlib import Path


def extract_frames_from_video(video_path, output_dir, num_frames=100):
    """
    Extract first N frames from video
    
    Args:
        video_path: Path to demo video
        output_dir: Output directory for frames
        num_frames: Number of frames to extract (default: 100)
    
    Returns:
        extracted_count: Number of frames extracted
    """
    print(f"\nExtracting frames from: {video_path}")
    print(f"Target frames: {num_frames}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Cannot open video: {video_path}")
        return 0
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"\nVideo Properties:")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps:.2f}")
    print(f"  Total Frames: {total_frames}")
    print(f"  Duration: {total_frames/fps:.2f} seconds")
    
    # Determine how many frames to extract
    frames_to_extract = min(num_frames, total_frames)
    
    print(f"\nExtracting {frames_to_extract} frames...")
    
    extracted = 0
    frame_idx = 0
    
    while frame_idx < frames_to_extract:
        ret, frame = cap.read()
        
        if not ret:
            print(f"\nWarning: Could only extract {extracted} frames")
            break
        
        # Save frame
        output_path = os.path.join(output_dir, f"frame_{frame_idx:04d}.png")
        cv2.imwrite(output_path, frame)
        
        extracted += 1
        frame_idx += 1
        
        # Progress indicator
        if frame_idx % 10 == 0:
            print(f"  Extracted {frame_idx}/{frames_to_extract} frames...", end='\r')
    
    cap.release()
    
    print(f"\n✓ Successfully extracted {extracted} frames")
    
    # Calculate time span
    time_span = extracted / fps
    print(f"  Time span: {time_span:.2f} seconds")
    print(f"  Output: {output_dir}/")
    
    return extracted


def main():
    """Main function"""
    print("="*80)
    print("Extract Frames from Demo Video for AI Review")
    print("="*80)
    
    # Configuration
    demo_dir = "demo_outputs"
    output_dir = "frames_for_review"
    num_frames = 100
    
    # Find IMA demo videos
    print(f"\nSearching for IMA demo videos in {demo_dir}/...")
    
    ima_videos = []
    patterns = [
        "*IMA*demo.mp4",
        "*ima*demo.mp4",
        "*IMA*.mp4"
    ]
    
    for pattern in patterns:
        ima_videos.extend(glob.glob(os.path.join(demo_dir, pattern)))
    
    # Remove duplicates
    ima_videos = list(set(ima_videos))
    ima_videos.sort()
    
    if not ima_videos:
        print("\nNo IMA demo videos found!")
        print(f"Please ensure demo videos are in {demo_dir}/")
        print("\nExpected naming pattern:")
        print("  - *IMA*demo.mp4")
        print("  - Lap-Ar-3_IMA_long_*_demo.mp4")
        return
    
    print(f"\nFound {len(ima_videos)} IMA video(s):")
    for i, video in enumerate(ima_videos, 1):
        print(f"  {i}. {os.path.basename(video)}")
    
    # Let user select if multiple videos
    if len(ima_videos) == 1:
        selected_video = ima_videos[0]
        print(f"\nUsing: {os.path.basename(selected_video)}")
    else:
        # Interactive selection
        print(f"\nWhich video do you want to extract frames from?")
        while True:
            try:
                choice = input(f"Enter number (1-{len(ima_videos)}) or press Enter for #1: ").strip()
                
                if choice == "":
                    # Default to first video
                    selected_idx = 0
                    break
                
                choice_num = int(choice)
                if 1 <= choice_num <= len(ima_videos):
                    selected_idx = choice_num - 1
                    break
                else:
                    print(f"Invalid choice. Please enter 1-{len(ima_videos)}")
            except ValueError:
                print("Invalid input. Please enter a number.")
        
        selected_video = ima_videos[selected_idx]
        print(f"\n✓ Selected: {os.path.basename(selected_video)}")
    
    # Extract frames
    print("\n" + "-"*80)
    
    extracted = extract_frames_from_video(
        selected_video,
        output_dir,
        num_frames
    )
    
    # Summary
    print("\n" + "="*80)
    print("Extraction Complete!")
    print("="*80)
    print(f"Extracted: {extracted} frames")
    print(f"Location: {output_dir}/")
    print(f"\nFrames are saved as:")
    print(f"  frame_0000.png")
    print(f"  frame_0001.png")
    print(f"  ...")
    print(f"  frame_{extracted-1:04d}.png")
    
    print(f"\n💡 Tips for AI Review:")
    print(f"  1. Upload frames to ChatGPT/Claude in batches (10-20 at a time)")
    print(f"  2. Ask about:")
    print(f"     - Annotation accuracy")
    print(f"     - Boundary smoothness")
    print(f"     - Color scheme appropriateness")
    print(f"     - Overall visual quality")
    print(f"  3. Frames span {extracted/15:.1f} seconds at 15 FPS")
    print("="*80)


if __name__ == "__main__":
    main()

