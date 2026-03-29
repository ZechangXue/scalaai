#!/usr/bin/env python3
"""
Optimized LLM Q&A CLI
Uses compressed historical data format to significantly reduce token consumption
"""
import argparse
import json
import re
import sys
import time
import shutil
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.config import LLMConfig
from llm.frame_selector import FrameSelector
from llm.llm_interpreter_optimized import OptimizedLLMInterpreter
from llm.state_exporter_optimized import OptimizedVideoStateExporter

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


def parse_time(time_str: str) -> float:
    """Parse time string to seconds"""
    time_str = time_str.strip().lower()
    
    if time_str.replace('.', '').isdigit():
        return float(time_str)
    
    if 'm' in time_str:
        return float(time_str.replace('m', '').replace('in', '')) * 60
    
    if 's' in time_str:
        return float(time_str.replace('s', '').replace('ec', ''))
    
    if ':' in time_str:
        parts = time_str.split(':')
        if len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        elif len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
    
    raise ValueError(f"Cannot parse time format: {time_str}")


def find_video_files(video_name: str) -> dict:
    """Auto-find video files (same logic as llm_export_smart.py)"""
    base_dir = Path.cwd()
    result = {
        'segmentation': None,
        'tracking': None,
        'frames': None
    }
    
    # 1. Find segmentation predictions (optional)
    seg_paths = [
        base_dir / "segmentation" / "demo_outputs" / "vessel_predictions" / "predictions.npz",
        base_dir / "segmentation" / "demo_outputs" / f"{video_name}_vessel_predictions" / "predictions.npz",
    ]
    
    for seg_path in seg_paths:
        if seg_path.exists():
            result['segmentation'] = seg_path
            print(f"[OK] Found segmentation predictions: {seg_path.relative_to(base_dir)}")
            break
    
    if not result['segmentation']:
        print(f"[!] Segmentation predictions not found (will use tracking data only)")
    
    # 2. Find tracking results (required)
    tracking_base = base_dir / "tracking" / "results" / video_name
    tracking_results = tracking_base / "tracking_results"
    
    if tracking_results.exists() and (tracking_results / "masks.npz").exists():
        result['tracking'] = tracking_results
        print(f"[OK] Found tracking results: {tracking_results.relative_to(base_dir)}")
    else:
        print(f"[ERROR] Tracking results not found: {tracking_results.relative_to(base_dir)}")
        return None
    
    # 3. Find video frames (required)
    frames_dir = tracking_base / "video_frames"
    if frames_dir.exists():
        frame_files = list(frames_dir.glob("*.jpg"))
        if frame_files:
            result['frames'] = frames_dir
            print(f"[OK] Found video frames: {frames_dir.relative_to(base_dir)} ({len(frame_files)} frames)")
        else:
            print(f"[ERROR] Video frames directory is empty: {frames_dir.relative_to(base_dir)}")
            return None
    else:
        print(f"[ERROR] Video frames not found: {frames_dir.relative_to(base_dir)}")
        return None
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Optimized Q&A system with auto-export (One-step workflow)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:

[*] ONE-STEP WORKFLOW (Auto-export + Q&A):
  python llm/llm_ask_optimized.py \\
      --video Lap-Ar-3_IMV_segment2_18-45_to_19-00_demo \\
      --sampling-interval 1.0 \\
      --interactive \\
      --show-frame

[*] Traditional workflow (use existing state):
  python llm/llm_ask_optimized.py \\
      --state llm/outputs/video_state.json \\
      --interactive \\
      --show-frame

[*] Single question mode:
  python llm/llm_ask_optimized.py \\
      --video Lap-Ar-3_IMV_segment2_18-45_to_19-00_demo \\
      --question "What happened around 120s?" \\
      --time 120
        """
    )
    
    # Main input: either --video (auto-export) or --state (use existing)
    parser.add_argument("--video", type=str, default=None,
                       help="Video name for auto-export (triggers automatic export)")
    parser.add_argument("--state", type=Path, default=None,
                       help="Existing video state JSON file path (skip auto-export)")
    
    # Auto-export parameters
    parser.add_argument("--sampling-interval", type=float, default=1.0,
                       help="Sampling interval in seconds (default: 1.0s/frame)")
    parser.add_argument("--fps", type=float, default=15.0,
                       help="Video FPS (default: 15.0)")
    parser.add_argument("--no-events", action="store_true",
                       help="Disable event detection during export")
    
    # Q&A parameters
    parser.add_argument("--question", type=str, default=None,
                       help="Question to ask")
    parser.add_argument("--time", type=str, default=None,
                       help="Target time (format: 120, 2:00, 2m, 120s)")
    parser.add_argument("--interactive", action="store_true",
                       help="Interactive Q&A mode")
    parser.add_argument("--output", type=Path, default=None,
                       help="Output JSON path")
    parser.add_argument("--show-frame", action="store_true",
                       help="Display selected frame image")
    parser.add_argument("--comparison", action="store_true",
                       help="Show side-by-side comparison (original vs annotated) when displaying frames")
    
    # Other
    parser.add_argument("--api-key", type=str, default=None,
                       help="OpenAI API key (override .env)")
    parser.add_argument("--keep-cache", action="store_true",
                       help="Keep cache (don't clear before auto-export)")
    
    args = parser.parse_args()
    
    # Validate input: must provide either --video or --state
    if not args.video and not args.state:
        print("[ERROR] Must provide either --video (for auto-export) or --state (use existing state)")
        print("\nExamples:")
        print("  # Auto-export + Q&A:")
        print("  python llm/llm_ask_optimized.py --video Lap-Ar-3_IMV_segment2_18-45_to_19-00_demo --interactive")
        print("\n  # Use existing state:")
        print("  python llm/llm_ask_optimized.py --state llm/outputs/video_state.json --interactive")
        return 1
    
    if args.video and args.state:
        print("[ERROR] Cannot specify both --video and --state. Choose one mode:")
        print("  --video: Auto-export mode (will regenerate state)")
        print("  --state: Use existing state")
        return 1
    
    # Validate configuration
    if not LLMConfig.validate() and not args.api_key:
        print("[ERROR] API key not configured. Set OPENAI_API_KEY in .env or use --api-key")
        return 1
    
    # Ensure directories exist
    LLMConfig.ensure_directories()
    
    # AUTO-EXPORT MODE
    if args.video:
        print("\n" + "="*80)
        print("[*] AUTO-EXPORT MODE")
        print("="*80)
        print(f"Video: {args.video}")
        print(f"Sampling interval: {args.sampling_interval}s")
        print(f"FPS: {args.fps}")
        print("="*80)
        
        # Clear cache (unless --keep-cache)
        cache_dir = Path("llm/cache")
        if cache_dir.exists() and not args.keep_cache:
            print(f"\n[*] Clearing cache: {cache_dir}")
            shutil.rmtree(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            print("[OK] Cache cleared")
        
        # Find video files
        print(f"\n[*] Searching for video files...")
        found_files = find_video_files(args.video)
        
        if not found_files:
            print("\n[ERROR] Required files not found")
            print("\nPlease ensure:")
            print("  1. Tracking module has processed this video")
            print("  2. Files are in standard locations:")
            print(f"     tracking/results/{args.video}/tracking_results/")
            print(f"     tracking/results/{args.video}/video_frames/")
            return 1
        
        # Create exporter
        print(f"\n[*] Creating video state exporter...")
        exporter = OptimizedVideoStateExporter(
            video_name=args.video,
            sampling_interval=args.sampling_interval,
            event_detection=not args.no_events
        )
        
        # Export state
        print(f"[*] Exporting video state (sampling: {args.sampling_interval}s)...")
        export_start = time.time()
        
        if found_files['segmentation'] and found_files['segmentation'].exists():
            print("[#] Mode: Segmentation + Tracking (full data)")
            video_state = exporter.export_from_combined(
                segmentation_predictions_path=found_files['segmentation'],
                tracking_results_path=found_files['tracking'],
                video_frames_dir=found_files['frames'],
                fps=args.fps
            )
        else:
            print("[#] Mode: Tracking only (no vessel data)")
            video_state = exporter.export_from_tracking_only(
                tracking_results_path=found_files['tracking'],
                video_frames_dir=found_files['frames'],
                fps=args.fps
            )
        
        if video_state is None:
            print("[ERROR] Export failed")
            return 1
        
        # Save state
        state_path = Path(f"llm/outputs/{args.video}_state.json")
        exporter.save_state(video_state, state_path)
        
        export_time = time.time() - export_start
        
        # Print statistics
        original_frames = video_state['total_frames']
        sampled_frames = video_state['sampled_frames']
        compression_ratio = 100 * (1 - sampled_frames / original_frames)
        
        print("\n" + "="*80)
        print("[T] Token Optimization Statistics")
        print("="*80)
        print(f"Original frames:  {original_frames:,}")
        print(f"Sampled frames:   {sampled_frames:,}")
        print(f"Compression:      {compression_ratio:.1f}%")
        print(f"Events:           {len(video_state.get('events', []))}")
        print(f"Export time:      {export_time:.1f}s")
        print("="*80)
        
        # Use the generated state
        args.state = state_path
        print(f"\n[OK] Video state exported to: {state_path}\n")
    
    # Load optimized video state
    print(f"[*] Loading optimized video state: {args.state}")
    with open(args.state, 'r', encoding='utf-8') as f:
        video_state = json.load(f)
    
    print(f"   Video: {video_state['video_id']}")
    print(f"   Duration: {video_state['duration_s']}s")
    print(f"   Sampled frames: {video_state['sampled_frames']} / {video_state['total_frames']}")
    print(f"   Compression: {100*(1-video_state['sampled_frames']/video_state['total_frames']):.1f}%")
    
    # Auto-find best video source for frame extraction
    video_name = video_state['video_id']
    
    # Priority 1: Tracked visualization video (vessels + instruments)
    tracked_video = Path(f"tracking/results/{video_name}/tracking_results/{video_name}_tracked.mp4")
    if tracked_video.exists():
        video_source = tracked_video
        print(f"[OK] Using tracked video (vessels + instruments): {tracked_video}")
    
    # Priority 2: Original frames directory (vessels only)
    elif (video_frames_dir := Path(f"tracking/results/{video_name}/video_frames")).exists():
        video_source = video_frames_dir
        print(f"[!] Using original frames (vessels only, no instruments): {video_frames_dir}")
    
    else:
        print(f"[ERROR] Video source not found")
        return 1
    
    args.video = video_source  # Set video source for frame extraction
    
    # 初始化组件
    selector = FrameSelector()
    interpreter = OptimizedLLMInterpreter(api_key=args.api_key)
    
    def ask_question(question: str, target_time: float = None):
        """处理单个问题 - 智能理解自然语言"""
        
        question_start_time = time.time()
        timings = {}
        
        # Detect question type
        question_lower = question.lower()
        
        # Detect if question requires visual analysis of multiple frames
        # Only use multi-frame for questions that CANNOT be answered from historical data alone
        requires_multi_frame_visual = any(phrase in question_lower for phrase in [
            'bleeding', 'blood', 'hemorrhage', 'tissue damage', 'injury', 'lesion',
            'abnormal', 'complication', 'color change', 'texture',
            '出血', '损伤', '异常', '病变'
        ])
        
        # Whole video questions that CAN be answered from data alone don't need multi-frame
        is_data_answerable_question = any(phrase in question_lower for phrase in [
            'how long', 'how many', 'when', 'average', 'ratio', 'percentage',
            'visible', 'position', 'coordinate', 'movement', 'trajectory',
            '多久', '多少', '什么时候', '平均', '比例'
        ])
        
        # 智能帧选择：用户指定帧 vs 自动选择 vs 全视频
        t0 = time.time()
        frames = video_state['frames']
        user_specified_frame = None  # 用户明确指定的帧号（如果有）
        frame_indices_to_extract = []  # 需要提取的所有帧
        
        if target_time is not None:
            # 明确指定时间 → 换算为帧号
            user_specified_frame = int(target_time * video_state['fps'])
            print(f"\nTarget time: {target_time:.1f}s -> Frame {user_specified_frame}")
        else:
            # 智能解析自然语言（支持中英文）
            question_lower = question.lower()
            
            # 检测时间表达：last second, first second, last N seconds, etc.
            time_expr_match = re.search(r'(last|first|final|initial)\s+(\d+\s+)?(second|seconds|sec|minute|minutes|min)', question_lower)
            if time_expr_match:
                position = time_expr_match.group(1)  # last/first/final/initial
                number = time_expr_match.group(2)  # number (optional)
                unit = time_expr_match.group(3)  # second/minute
                
                # Calculate target time
                duration = video_state['duration_s']
                if position in ['last', 'final']:
                    # Last N seconds/minutes
                    if number:
                        offset = float(number.strip())
                        if 'min' in unit:
                            offset *= 60
                        target_t = max(0, duration - offset)
                    else:
                        # Just "last second" = last 1 second
                        target_t = max(0, duration - 1.0)
                    user_specified_frame = int(target_t * video_state['fps'])
                    print(f"\n[>] Smart selection: Last second/minute (t={target_t:.1f}s)")
                else:  # first/initial
                    if number:
                        offset = float(number.strip())
                        if 'min' in unit:
                            offset *= 60
                        target_t = min(duration, offset)
                    else:
                        # Just "first second" = first 1 second
                        target_t = 1.0
                    user_specified_frame = int(target_t * video_state['fps'])
                    print(f"\n[>] Smart selection: First second/minute (t={target_t:.1f}s)")
            
            # 检测具体帧号：第X帧、帧X、frame X
            elif (frame_number_match := re.search(r'第?(\d+)帧|帧\s*(\d+)|frame\s*(\d+)', question_lower)):
                # 用户明确指定帧号
                user_specified_frame = int([g for g in frame_number_match.groups() if g][0])
                print(f"\n[>] User specified: Frame {user_specified_frame}")
            
            # First frame
            elif any(word in question_lower for word in ['第一帧', '第1帧', '最初', '起始', '开始时', 'first frame', 'beginning', 'start', 'initial']):
                user_specified_frame = frames[0]['frame_idx']
                print(f"\n[>] Smart selection: First frame")
            
            # Last frame
            elif any(word in question_lower for word in ['最后一帧', 'last frame', 'final frame']):
                user_specified_frame = frames[-1]['frame_idx']
                print(f"\n[>] Smart selection: Last frame")
            
            # Middle frame
            elif any(word in question_lower for word in ['中间', '中段', '中部', 'middle', 'center', 'mid']):
                user_specified_frame = frames[len(frames)//2]['frame_idx']
                print(f"\n[>] Smart selection: Middle frame")
            
            # IMA clearest
            elif any(word in question_lower for word in ['ima最清晰', 'ima最明显', 'ima clearest', 'ima most visible']):
                ima_frames = [f for f in frames if f.get('ima_visible', False)]
                if ima_frames:
                    user_specified_frame = max(ima_frames, key=lambda f: f.get('ima_bbox', [0,0,0,0])[2] * f.get('ima_bbox', [0,0,0,0])[3])['frame_idx']
                    print(f"\n[>] Smart selection: IMA clearest frame")
                else:
                    user_specified_frame = frames[-1]['frame_idx']
                    print(f"\n[>] IMA not detected, using last frame")
            
            # IMV clearest
            elif any(word in question_lower for word in ['imv最清晰', 'imv最明显', 'imv clearest', 'imv most visible']):
                imv_frames = [f for f in frames if f.get('imv_visible', False)]
                if imv_frames:
                    user_specified_frame = max(imv_frames, key=lambda f: f.get('imv_bbox', [0,0,0,0])[2] * f.get('imv_bbox', [0,0,0,0])[3])['frame_idx']
                    print(f"\n[>] Smart selection: IMV clearest frame")
                else:
                    user_specified_frame = frames[-1]['frame_idx']
                    print(f"\n[>] IMV not detected, using last frame")
            
            # Default: check if multi-frame visual analysis is needed
            elif requires_multi_frame_visual:
                # Extract ALL sampled frames for visual inspection (e.g., bleeding detection)
                frame_indices_to_extract = [f['frame_idx'] for f in frames]
                print(f"\n[>] Smart selection: Multi-frame visual analysis ({len(frame_indices_to_extract)} frames)")
                print(f"   Reason: Question requires visual inspection beyond historical data")
            
            # Final default: clearest frame + historical data
            else:
                user_specified_frame = max(frames, key=lambda f: f.get('clarity_score', 0))['frame_idx']
                print(f"\n[>] Smart selection: Single reference frame (highest clarity)")
                if 'whole video' in question_lower or 'entire video' in question_lower or '整个视频' in question_lower:
                    print(f"   Note: Question is about whole video, but historical data should suffice")
                    print(f"   Data available: {len(frames)} sampled frames with full statistics")
        
        timings['Frame selection'] = time.time() - t0
        
        # Determine frames to extract
        if frame_indices_to_extract:
            # Multiple frames for whole video
            actual_frame_indices = frame_indices_to_extract
        else:
            # Single frame
            actual_frame_indices = [user_specified_frame]
        
        # Extract frame images
        t0 = time.time()
        frame_image_paths = []
        
        for frame_idx in actual_frame_indices:
            frame_image_path = LLMConfig.CACHE_DIR / f"{video_state['video_id']}_frame_{frame_idx}.jpg"
            
            if not frame_image_path.exists():
                print(f"[*] Extracting frame {frame_idx}...")
                success = selector.extract_frame_image(args.video, frame_idx, frame_image_path)
                if not success:
                    print(f"[ERROR] Frame extraction failed for frame {frame_idx}")
                    continue
            
            frame_image_paths.append(frame_image_path)
        
        if not frame_image_paths:
            print("[ERROR] No frames extracted")
            return None
        
        timings['Frame extraction'] = time.time() - t0
        
        print(f"   Extracted {len(frame_image_paths)} frame(s) for analysis")
        
        # Determine reference time for context
        if len(actual_frame_indices) == 1:
            # Single frame
            actual_frame_idx = actual_frame_indices[0]
            reference_frame_meta = min(frames, key=lambda f: abs(f['frame_idx'] - actual_frame_idx))
            print(f"   Reference frame: {actual_frame_idx} @ t={actual_frame_idx/video_state['fps']:.1f}s")
            if abs(reference_frame_meta['frame_idx'] - actual_frame_idx) > 0:
                print(f"   Nearest sampled frame: {reference_frame_meta['frame_idx']} (for historical context)")
            target_time_for_llm = actual_frame_idx / video_state['fps']
        else:
            # Multiple frames (whole video)
            print(f"   Analyzing frames: {actual_frame_indices[0]} to {actual_frame_indices[-1]}")
            target_time_for_llm = None  # Whole video analysis
        
        # Display frame image (if enabled) - only show first frame for preview
        if args.show_frame and frame_image_paths and frame_image_paths[0].exists():
            # Check if user wants side-by-side comparison
            if args.comparison:
                # Try to create side-by-side comparison (original vs annotated)
                preview_frame_idx = actual_frame_indices[0]
                comparison_path = LLMConfig.CACHE_DIR / f"{video_state['video_id']}_frame_{preview_frame_idx}_comparison.jpg"
                
                # Find raw original video (without any annotations)
                original_video, is_raw = selector.find_original_video(video_state['video_id'])
                
                if original_video:
                    # Extract original frame (fps-aligned if raw video)
                    original_frame_path = LLMConfig.CACHE_DIR / f"{video_state['video_id']}_frame_{preview_frame_idx}_original.jpg"
                    
                    # Get target fps from video_state
                    target_fps = video_state.get('fps', 15.0)
                    
                    if selector.extract_frame_image(original_video, preview_frame_idx, original_frame_path, 
                                                   is_raw_original=is_raw, target_fps=target_fps):
                        # Load both frames (first frame for preview)
                        original_frame = cv2.imread(str(original_frame_path))
                        annotated_frame = cv2.imread(str(frame_image_paths[0]))
                        
                        if original_frame is not None and annotated_frame is not None:
                            # Create comparison image
                            selector.create_comparison_image(original_frame, annotated_frame, comparison_path)
                            print(f"[OK] Created comparison image: {comparison_path.name}")
                            
                            # Display comparison image
                            if PIL_AVAILABLE:
                                try:
                                    img = Image.open(comparison_path)
                                    img.show()
                                    if len(frame_image_paths) > 1:
                                        print(f"[IMG] Comparison: Original | Annotated (Preview: frame {actual_frame_indices[0]}/{len(frame_image_paths)})")
                                    else:
                                        print(f"[IMG] Comparison: Original | Annotated")
                                except Exception as e:
                                    print(f"[!] Cannot display comparison image: {e}")
                            else:
                                print(f"[!] PIL not installed, cannot display image. Image path: {comparison_path}")
                        else:
                            print(f"[!] Failed to load frames for comparison")
                            # Fallback: show annotated only
                            if PIL_AVAILABLE:
                                try:
                                    img = Image.open(frame_image_paths[0])
                                    img.show()
                                    if len(frame_image_paths) > 1:
                                        print(f"[IMG] Annotated frame opened: {frame_image_paths[0].name} (preview: 1/{len(frame_image_paths)} frames)")
                                    else:
                                        print(f"[IMG] Annotated frame opened: {frame_image_paths[0].name}")
                                except Exception as e:
                                    print(f"[!] Cannot display image: {e}")
                    else:
                        print(f"[!] Failed to extract original frame, showing annotated frame only")
                        # Fallback: show annotated only
                        if PIL_AVAILABLE:
                            try:
                                img = Image.open(frame_image_paths[0])
                                img.show()
                                if len(frame_image_paths) > 1:
                                    print(f"[IMG] Annotated frame opened: {frame_image_paths[0].name} (preview: 1/{len(frame_image_paths)} frames)")
                                else:
                                    print(f"[IMG] Annotated frame opened: {frame_image_paths[0].name}")
                            except Exception as e:
                                print(f"[!] Cannot display image: {e}")
                else:
                    # No original video found, show annotated frame only
                    print(f"[!] Original video not found, showing annotated frame only")
                    if PIL_AVAILABLE:
                        try:
                            img = Image.open(frame_image_paths[0])
                            img.show()
                            if len(frame_image_paths) > 1:
                                print(f"[IMG] Annotated frame opened: {frame_image_paths[0].name} (preview: 1/{len(frame_image_paths)} frames)")
                            else:
                                print(f"[IMG] Annotated frame opened: {frame_image_paths[0].name}")
                        except Exception as e:
                            print(f"[!] Cannot display image: {e}")
                    else:
                        print(f"[!] PIL not installed, cannot display image. Image path: {frame_image_paths[0]}")
            else:
                # Simple mode: just show annotated frame (fast)
                if PIL_AVAILABLE:
                    try:
                        img = Image.open(frame_image_paths[0])
                        img.show()
                        if len(frame_image_paths) > 1:
                            print(f"[IMG] Annotated frame opened: {frame_image_paths[0].name} (preview: 1/{len(frame_image_paths)} frames)")
                        else:
                            print(f"[IMG] Annotated frame opened: {frame_image_paths[0].name}")
                    except Exception as e:
                        print(f"[!] Cannot display image: {e}")
                else:
                    print(f"[!] PIL not installed, cannot display image. Image path: {frame_image_paths[0]}")
        
        # Get answer (pass all frames for multi-frame analysis)
        t0 = time.time()
        result = interpreter.answer_question(
            question=question,
            video_state=video_state,
            frame_image_paths=frame_image_paths,
            target_time=target_time_for_llm if target_time is None else target_time
        )
        timings['LLM API call'] = time.time() - t0
        
        # Add timing information to result
        total_time = time.time() - question_start_time
        if result and 'error' not in result:
            result['timings'] = timings
            result['timings']['Total'] = total_time
        
        return result
    
    # Interactive mode
    if args.interactive:
        print("\n" + "="*80)
        print("[AI] Optimized Interactive Q&A Mode")
        print("="*80)
        print("Ask questions about the video. Enter 'quit' or 'exit' to exit.")
        print("Specify time: add @120s, @2:00, etc. after your question")
        print(f"[#] Token optimization: Using sampled data (saving ~{100*(1-video_state['sampled_frames']/video_state['total_frames']):.0f}%)")
        if args.show_frame:
            print("[IMG] Frame display: Enabled (reference frame will be shown for each answer)")
        print()
        
        total_tokens = 0
        
        while True:
            try:
                user_input = input("\n[Q] Your question: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print(f"\n[#] Total tokens used: {total_tokens}")
                    print("Goodbye!")
                    break
                
                if not user_input:
                    continue
                
                # Parse time hint
                target_time = None
                if '@' in user_input:
                    parts = user_input.split('@')
                    user_input = parts[0].strip()
                    time_str = parts[1].strip().split()[0]
                    try:
                        target_time = parse_time(time_str)
                    except ValueError as e:
                        print(f"[!] {e}")
                
                result = ask_question(user_input, target_time)
                
                if result and "error" not in result:
                    print("\n" + "-"*80)
                    print("[A] Answer:")
                    print("-"*80)
                    print(result['answer'])
                    
                    # Token statistics
                    usage = result.get('token_usage', {})
                    tokens_used = usage.get('total_tokens', 0)
                    total_tokens += tokens_used
                    
                    print(f"\n[T] Tokens: {tokens_used} (total: {total_tokens})")
                    
                    # Performance statistics
                    timings = result.get('timings', {})
                    if timings:
                        print(f"\n[TIME] Performance:")
                        for stage, duration in timings.items():
                            if stage != 'Total':
                                print(f"   {stage}: {duration:.3f}s")
                        print(f"   {'='*20}")
                        print(f"   Total: {timings['Total']:.3f}s")
                    
                elif result:
                    print(f"[ERROR] Error: {result.get('error')}")
                    
            except KeyboardInterrupt:
                print(f"\n\n[#] Total tokens used: {total_tokens}")
                print("Goodbye!")
                break
            except Exception as e:
                print(f"[ERROR] Error: {e}")
    
    # Single question mode
    elif args.question:
        target_time = None
        if args.time:
            try:
                target_time = parse_time(args.time)
            except ValueError as e:
                print(f"[ERROR] {e}")
                return 1
        
        result = ask_question(args.question, target_time)
        
        if result and "error" not in result:
            # Save (if specified)
            if args.output:
                with open(args.output, 'w', encoding='utf-8') as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                print(f"\n[OK] Answer saved: {args.output}")
            
            # Display answer
            print("\n" + "="*80)
            print("Question:")
            print(result['question'])
            print("\nAnswer:")
            print("="*80)
            print(result['answer'])
            
            # Token statistics
            usage = result.get('token_usage', {})
            print(f"\n[T] Token usage: {usage.get('total_tokens', 0)}")
            print(f"   Prompt: {usage.get('prompt_tokens', 0)}")
            print(f"   Completion: {usage.get('completion_tokens', 0)}")
            
            # Performance statistics
            timings = result.get('timings', {})
            if timings:
                print(f"\n[TIME] Performance analysis (Q&A stage):")
                for stage, duration in timings.items():
                    if stage != 'Total':
                        percentage = (duration / timings['Total']) * 100 if timings['Total'] > 0 else 0
                        print(f"   {stage:15s}: {duration:6.3f}s  ({percentage:5.1f}%)")
                print(f"   {'='*35}")
                print(f"   {'Total':15s}: {timings['Total']:6.3f}s  (100.0%)")
            
            if result.get('disclaimer'):
                print("\n" + result['disclaimer'])
        else:
            print(f"[ERROR] Error: {result.get('error') if result else 'Unknown error'}")
            return 1
    
    else:
        print("[ERROR] Please provide --question or use --interactive mode")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

