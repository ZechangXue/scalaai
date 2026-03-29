"""
Split Long Video Segments
Extract longer IMA and IMV segments from Lap-Ar-3.mp4
"""
import os
import subprocess


def time_to_seconds(time_str):
    """
    Convert time string to seconds
    
    Args:
        time_str: Time string in format "MM:SS" or "H:MM:SS"
    
    Returns:
        seconds: Total seconds
    """
    parts = time_str.split(':')
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + int(seconds)
    elif len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + int(seconds)
    else:
        raise ValueError(f"Invalid time format: {time_str}")


def format_time(seconds):
    """
    Convert seconds to HH:MM:SS format
    
    Args:
        seconds: Total seconds
    
    Returns:
        time_str: Formatted time string
    """
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def split_video_segment(input_video, start_time, end_time, output_path):
    """
    Split video segment using ffmpeg with high quality encoding
    
    Args:
        input_video: Input video path
        start_time: Start time in seconds
        end_time: End time in seconds
        output_path: Output video path
    
    Returns:
        success: Whether successful
    """
    duration = end_time - start_time
    
    print(f"\nExtracting segment: {format_time(start_time)} -> {format_time(end_time)}")
    print(f"Duration: {duration} seconds ({duration/60:.1f} minutes)")
    print(f"Output: {output_path}")
    
    # FFmpeg command with high quality encoding
    cmd = [
        'ffmpeg',
        '-ss', format_time(start_time),
        '-i', input_video,
        '-t', format_time(duration),
        '-c:v', 'libx264',
        '-preset', 'medium',
        '-crf', '18',
        '-c:a', 'aac',
        '-b:a', '192k',
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        '-force_key_frames', 'expr:gte(t,0)',
        '-y',
        output_path
    ]
    
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        if result.returncode == 0:
            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path) / (1024 * 1024)
                print(f"✓ Success! File size: {file_size:.2f} MB")
                return True
            else:
                print(f"✗ Failed: Output file not created")
                return False
        else:
            print(f"✗ FFmpeg error:")
            print(result.stderr)
            return False
            
    except FileNotFoundError:
        print("\nError: ffmpeg not found!")
        print("Please ensure ffmpeg is installed and in system PATH")
        return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def main():
    """Main function"""
    # Configuration
    input_video = "Lap-Ar-3.MP4"
    output_dir = "video"
    
    # Define segments to extract
    segments = [
        {
            'label': 'IMA',
            'start': '8:50',
            'end': '12:05',
            'output': 'Lap-Ar-3_IMA_long_08-50_to_12-05.mp4'
        },
        {
            'label': 'IMV',
            'start': '16:42',
            'end': '20:45',
            'output': 'Lap-Ar-3_IMV_long_16-42_to_20-45.mp4'
        },
    ]
    
    print("="*80)
    print("Long Video Segment Extraction")
    print("="*80)
    print(f"Input video: {input_video}")
    print(f"Output directory: {output_dir}")
    print(f"Segments to extract: {len(segments)}")
    
    # Check input video
    if not os.path.exists(input_video):
        print(f"\nError: Input video not found: {input_video}")
        print("Please ensure the video file is in the current directory")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Process each segment
    success_count = 0
    failed_count = 0
    
    for i, segment in enumerate(segments, 1):
        print("\n" + "-"*80)
        print(f"Segment {i}/{len(segments)}: {segment['label']}")
        print("-"*80)
        
        # Convert time to seconds
        start_seconds = time_to_seconds(segment['start'])
        end_seconds = time_to_seconds(segment['end'])
        
        # Output path
        output_path = os.path.join(output_dir, segment['output'])
        
        # Split video
        if split_video_segment(input_video, start_seconds, end_seconds, output_path):
            success_count += 1
        else:
            failed_count += 1
    
    # Summary
    print("\n" + "="*80)
    print("Extraction Complete!")
    print("="*80)
    print(f"Success: {success_count}/{len(segments)}")
    print(f"Failed: {failed_count}/{len(segments)}")
    
    if success_count > 0:
        print(f"\nLong segments saved to: {output_dir}/")
        print("\nExtracted segments:")
        for segment in segments:
            output_path = os.path.join(output_dir, segment['output'])
            if os.path.exists(output_path):
                duration = time_to_seconds(segment['end']) - time_to_seconds(segment['start'])
                print(f"  ✓ {segment['output']} ({duration}s = {duration/60:.1f}min)")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()



