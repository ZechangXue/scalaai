"""
Frame Selector
Selects the most representative frame from a video based on clarity and other metrics
"""
import json
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class FrameSelector:
    """
    Select optimal frames for LLM interpretation
    """
    
    def __init__(self, window_size: int = 10, min_clarity: float = 0.5):
        """
        Initialize frame selector
        
        Args:
            window_size: Number of final frames to consider
            min_clarity: Minimum acceptable clarity score
        """
        self.window_size = window_size
        self.min_clarity = min_clarity
    
    def select_best_frame(self, video_state: Dict, preference: str = "latest") -> Dict:
        """
        Select the best frame from video state
        
        Args:
            video_state: Video state dictionary
            preference: Selection strategy ("latest", "clearest", "middle")
            
        Returns:
            Selected frame data
        """
        frames = video_state["frames"]
        
        if not frames:
            return None
        
        # Get candidate frames (last N frames)
        candidate_frames = frames[-self.window_size:] if len(frames) > self.window_size else frames
        
        # Filter by minimum clarity
        valid_frames = [f for f in candidate_frames if f.get("clarity_score", 0) >= self.min_clarity]
        
        if not valid_frames:
            print(f"⚠️  No frames meet min clarity {self.min_clarity}, using best available")
            valid_frames = candidate_frames
        
        # Select based on preference
        if preference == "clearest":
            best_frame = max(valid_frames, key=lambda f: f.get("clarity_score", 0))
        elif preference == "middle":
            best_frame = valid_frames[len(valid_frames) // 2]
        else:  # latest
            best_frame = valid_frames[-1]
        
        return best_frame
    
    def extract_frame_image(self, video_path: Path, frame_idx: int, output_path: Path, 
                           time_seconds: float = None, is_raw_original: bool = False, target_fps: float = 15.0) -> bool:
        """
        Extract specific frame from video
        
        Args:
            video_path: Path to video file or frames directory
            frame_idx: Frame index to extract
            output_path: Output image path
            time_seconds: (Deprecated) Not used
            is_raw_original: If True, this is raw original video that needs fps alignment
            target_fps: Target FPS used in segmentation (default: 15.0)
            
        Returns:
            True if successful
        """
        # Check if video_path is a directory (frames folder)
        if video_path.is_dir():
            # Try to read frame directly from frames directory
            frame_file = video_path / f"{frame_idx:05d}.jpg"
            if not frame_file.exists():
                # Try alternative naming
                frame_file = video_path / f"frame_{frame_idx:05d}.jpg"
            
            if frame_file.exists():
                frame = cv2.imread(str(frame_file))
                if frame is not None:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(output_path), frame)
                    print(f"[OK] Extracted frame {frame_idx} from: {frame_file}")
                    return True
            
            print(f"[!] Frame file not found: {frame_file}")
            return False
        
        # If video_path is a file, use VideoCapture
        cap = cv2.VideoCapture(str(video_path))
        
        if is_raw_original:
            # For raw original video, need to account for fps difference
            # Get original video fps
            original_fps = cap.get(cv2.CAP_PROP_FPS)
            
            if abs(original_fps - target_fps) < 0.1:
                # FPS is same, direct frame_idx
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                print(f"[*] Extracting frame {frame_idx} from raw video (fps={original_fps:.1f})")
            else:
                # FPS is different, calculate corresponding frame in original video
                # demo_frame_N corresponds to original_frame_(N * original_fps / target_fps)
                original_frame_idx = int(frame_idx * original_fps / target_fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, original_frame_idx)
                print(f"[*] Extracting original frame {original_frame_idx} (demo frame {frame_idx}, fps: {original_fps:.1f}->{target_fps:.1f})")
        else:
            # For processed video (demo/tracked), direct frame_idx
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            print(f"[*] Extracting frame {frame_idx} from processed video")
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print(f"[!] Failed to extract frame from {video_path}")
            return False
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), frame)
        print(f"[OK] Extracted frame to: {output_path}")
        return True
    
    def find_original_video(self, video_name: str) -> Tuple[Optional[Path], bool]:
        """
        Find the raw original video (without any annotations)
        
        Search priority:
        1. segmentation/video/{video_name}.mp4 (raw input video - preferred)
        2. tracking/video/{video_name}.mp4 (alternative location)
        
        Args:
            video_name: Video name without extension
            
        Returns:
            Tuple of (video_path, is_raw) where is_raw indicates if fps alignment is needed
        """
        base_dir = Path.cwd()
        
        # Generate candidate names
        candidate_names = [video_name]
        
        # If video_name ends with '_demo', try without it
        if video_name.endswith('_demo'):
            candidate_names.append(video_name[:-5])  # Remove '_demo'
        
        # Search for RAW original video
        for name in candidate_names:
            search_paths = [
                # Priority 1: Raw original video (needs fps alignment)
                (base_dir / "segmentation" / "video" / f"{name}.mp4", True),
                # Priority 2: Tracking video directory
                (base_dir / "tracking" / "video" / f"{name}.mp4", True),
            ]
            
            for video_path, is_raw in search_paths:
                if video_path.exists():
                    video_type = "raw original" if is_raw else "processed"
                    print(f"[OK] Found {video_type} video: {video_path.relative_to(base_dir)}")
                    return video_path, is_raw
        
        print(f"[!] Original video not found. Tried:")
        for name in candidate_names:
            print(f"    - segmentation/video/{name}.mp4 (raw)")
            print(f"    - tracking/video/{name}.mp4")
        return None, False
    
    def create_comparison_image(self, original_frame: np.ndarray, annotated_frame: np.ndarray, 
                               output_path: Path) -> bool:
        """
        Create side-by-side comparison image (original vs annotated)
        
        Args:
            original_frame: Original unannotated frame
            annotated_frame: Frame with segmentation and tracking annotations
            output_path: Output path for comparison image
            
        Returns:
            True if successful
        """
        # Ensure both frames have the same height
        h1, w1 = original_frame.shape[:2]
        h2, w2 = annotated_frame.shape[:2]
        
        if h1 != h2:
            # Resize to match heights
            target_h = max(h1, h2)
            original_frame = cv2.resize(original_frame, (int(w1 * target_h / h1), target_h))
            annotated_frame = cv2.resize(annotated_frame, (int(w2 * target_h / h2), target_h))
            h1, w1 = original_frame.shape[:2]
            h2, w2 = annotated_frame.shape[:2]
        
        # Create comparison image (side by side)
        comparison = np.zeros((h1, w1 + w2, 3), dtype=np.uint8)
        comparison[:, :w1] = original_frame
        comparison[:, w1:] = annotated_frame
        
        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2
        
        # "Original" label on left
        text = "Original"
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        text_x = (w1 - text_size[0]) // 2
        cv2.putText(comparison, text, (text_x, 40), font, font_scale, (255, 255, 255), thickness + 2)
        cv2.putText(comparison, text, (text_x, 40), font, font_scale, (0, 255, 0), thickness)
        
        # "Annotated" label on right
        text = "Annotated"
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        text_x = w1 + (w2 - text_size[0]) // 2
        cv2.putText(comparison, text, (text_x, 40), font, font_scale, (255, 255, 255), thickness + 2)
        cv2.putText(comparison, text, (text_x, 40), font, font_scale, (255, 165, 0), thickness)
        
        # Draw dividing line
        cv2.line(comparison, (w1, 0), (w1, h1), (255, 255, 255), 3)
        
        # Save comparison image
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), comparison)
        return True
    
    def get_temporal_context(self, video_state: Dict, target_time: float, 
                           window_seconds: float = 5.0) -> List[Dict]:
        """
        Get frames within a temporal window around target time
        
        Args:
            video_state: Video state dictionary
            target_time: Target timestamp in seconds
            window_seconds: Size of temporal window
            
        Returns:
            List of frame data within window
        """
        frames = video_state["frames"]
        
        context_frames = [
            f for f in frames
            if abs(f["t"] - target_time) <= window_seconds / 2
        ]
        
        return context_frames
    
    def find_nearest_frame(self, video_state: Dict, target_time: float) -> Dict:
        """
        Find frame closest to target timestamp
        
        Args:
            video_state: Video state dictionary
            target_time: Target timestamp in seconds
            
        Returns:
            Nearest frame data
        """
        frames = video_state["frames"]
        
        if not frames:
            return None
        
        nearest = min(frames, key=lambda f: abs(f["t"] - target_time))
        return nearest
    
    def analyze_visibility_stats(self, frames: List[Dict]) -> Dict:
        """
        Compute visibility statistics over a set of frames
        
        Args:
            frames: List of frame data
            
        Returns:
            Statistics dictionary
        """
        if not frames:
            return {}
        
        ima_visible_count = sum(1 for f in frames if f.get("ima_visible"))
        imv_visible_count = sum(1 for f in frames if f.get("imv_visible"))
        
        avg_clarity = np.mean([f.get("clarity_score", 0) for f in frames])
        
        # Count frames with left vs right arm activity
        left_arm_frames = sum(1 for f in frames if f.get("left_arm_tip") is not None)
        right_arm_frames = sum(1 for f in frames if f.get("right_arm_tip") is not None)
        
        dominant_arm = "left" if left_arm_frames > right_arm_frames else "right" if right_arm_frames > 0 else "none"
        
        stats = {
            "total_frames": len(frames),
            "time_range": f"{frames[0]['t']:.1f}s - {frames[-1]['t']:.1f}s",
            "ima_visible_ratio": round(ima_visible_count / len(frames), 2) if ima_visible_count else 0,
            "imv_visible_ratio": round(imv_visible_count / len(frames), 2) if imv_visible_count else 0,
            "avg_clarity": round(avg_clarity, 2),
            "dominant_arm": dominant_arm,
            "both_arms_active": left_arm_frames > 0 and right_arm_frames > 0
        }
        
        return stats

