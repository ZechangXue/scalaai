"""
LLM API - 为 Web 应用提供 LLM 解释功能接口
封装现有的 LLM 逻辑供 webapp 调用
"""
import os
import sys
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import cv2

# Import LLM modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.config import LLMConfig
from llm.frame_selector import FrameSelector
from llm.llm_interpreter_optimized import OptimizedLLMInterpreter
from llm.state_exporter_optimized import OptimizedVideoStateExporter

# 确保 CACHE_DIR 存在
LLMConfig.ensure_directories()


def _detect_visual_description_request(question: str) -> bool:
    """
    检测用户问题是否请求视觉描述/分析
    
    触发条件：
    - 包含描述类关键词：描述、describe、发生、事情、画面、看到、图像等
    - 包含时间+视觉关键词组合：如"第X秒发生了什么"
    
    Args:
        question: 用户问题
    
    Returns:
        True: 需要视觉分析模式（发送图像到GPT-5）
        False: 普通问答模式（仅JSON数据用gpt-4o-mini）
    """
    question_lower = question.lower()
    
    # 中文描述关键词
    chinese_keywords = [
        '描述', '形容', '画面', '图像', '看到', '看见', '观察',
        '发生了什么', '发生的事', '什么事', '什么情况',
        '场景', '视野', '显示'
    ]
    
    # 英文描述关键词
    english_keywords = [
        'describe', 'description', 'what happened', 'what\'s happening',
        'what is happening', 'what do you see', 'what can you see',
        'show', 'display', 'scene', 'visual', 'image', 'picture',
        'what\'s going on', 'what is going on', 'tell me about',
        'highlight', 'point out', 'locate', 'find'
    ]
    
    # 步骤识别关键词（需要vision模式）
    step_keywords = [
        'step', 'stage', 'phase', 'procedure',
        '步骤', '阶段', '流程',
        'what step', 'which step', 'current step',
        '什么步骤', '当前步骤', '现在步骤'
    ]
    
    # 检查是否包含任何关键词
    all_keywords = chinese_keywords + english_keywords + step_keywords
    for keyword in all_keywords:
        if keyword in question_lower:
            return True
    
    return False


def _vlm_frame_path_from_overlay_sample(overlay_sample_path: Path) -> Path:
    """
    sample_frames 下为分割叠加图（便于报告/前端展示）；VLM/视觉问答发送 sample_frames_original
    中与之一一对应的原帧。缺失时回退为叠加图（兼容旧任务）。
    """
    p = Path(overlay_sample_path)
    if not p.exists():
        return p
    if p.parent.name != "sample_frames":
        return p
    original = p.parent.parent / "sample_frames_original" / p.name
    if original.exists():
        print(f"[LLM] VLM vision uses original frame file: {original.name}")
    else:
        print(f"[LLM] Warning: missing original sample {original}, using overlay for vision")
    return original if original.exists() else p


def export_video_state(
    video_name: str,
    fps: float = 15.0,
    sampling_interval: float = 1.0,
    enable_events: bool = True,
    clear_cache: bool = False,
    use_cv_assist: bool = True,
) -> Dict[str, any]:
    """
    导出视频状态（用于 LLM 分析）
    
    Args:
        video_name: 视频名称（通常是 {name}_demo）
        fps: 视频 FPS
        sampling_interval: 采样间隔（秒）
        enable_events: 是否启用事件检测
        clear_cache: 是否清除缓存
        use_cv_assist: True=完整逐帧 CV 分析（大 JSON）；False=仅 Phase 检测所需最小分割特征（小且快，后续由 preload 写成纯阶段时间轴）
    
    Returns:
        Dict 包含:
            - success: bool
            - state_file: str (JSON 状态文件路径)
            - frames_count: int
            - error: Optional[str]
    """
    try:
        # 清除缓存
        if clear_cache:
            cache_dir = Path(__file__).parent / "cache"
            if cache_dir.exists():
                shutil.rmtree(cache_dir)
                cache_dir.mkdir(exist_ok=True)
                print(f"[LLM] Cache cleared")
        
        # 确保目录存在
        LLMConfig.ensure_directories()
        
        # 自动查找文件（使用与 llm_ask_optimized.py 相同的逻辑）
        # 优先使用 Path.cwd()，但如果路径不存在，尝试使用 __file__ 定位项目根目录
        base_dir = Path.cwd()
        
        # 验证路径是否正确（检查 tracking 目录是否存在）
        test_tracking_dir = base_dir / "tracking" / "results"
        if not test_tracking_dir.exists():
            # 如果当前工作目录不对，尝试从 llm/api.py 的位置推断项目根目录
            llm_dir = Path(__file__).parent.resolve()
            base_dir = llm_dir.parent
            print(f"[LLM] Path.cwd() not correct, using base_dir from __file__: {base_dir}")
        else:
            print(f"[LLM] Using base_dir from Path.cwd(): {base_dir}")
        
        print(f"[LLM] base_dir: {base_dir}")
        print(f"[LLM] video_name: {video_name}")
        
        # 查找分割预测（可选）
        # 扩展搜索路径，包括多种可能的保存位置
        seg_paths = [
            # 标准路径：segmentation/demo_outputs/vessel_predictions/predictions.npz
            base_dir / "segmentation" / "demo_outputs" / "vessel_predictions" / "predictions.npz",
            # 视频特定路径：segmentation/demo_outputs/{video_name}_vessel_predictions/predictions.npz
            base_dir / "segmentation" / "demo_outputs" / f"{video_name}_vessel_predictions" / "predictions.npz",
            # 如果video_name包含_demo后缀，尝试去掉
            base_dir / "segmentation" / "demo_outputs" / f"{video_name.replace('_demo', '')}_vessel_predictions" / "predictions.npz",
        ]
        
        # 如果上述路径都找不到，尝试递归搜索
        segmentation_file = None
        for seg_path in seg_paths:
            if seg_path.exists():
                segmentation_file = seg_path
                print(f"[LLM] Found segmentation: {seg_path.relative_to(base_dir)}")
                break
        
        # 如果还是找不到，尝试在 segmentation/demo_outputs 目录下递归搜索
        if not segmentation_file:
            demo_outputs_dir = base_dir / "segmentation" / "demo_outputs"
            if demo_outputs_dir.exists():
                # 递归搜索所有 predictions.npz 文件
                for npz_file in demo_outputs_dir.rglob("predictions.npz"):
                    segmentation_file = npz_file
                    print(f"[LLM] Found segmentation (recursive search): {npz_file.relative_to(base_dir)}")
                    break
        
        if not segmentation_file:
            print(f"[LLM] Segmentation predictions not found (will use tracking data only)")
            print(f"[LLM] Searched paths:")
            for seg_path in seg_paths:
                print(f"  - {seg_path.relative_to(base_dir)} (exists: {seg_path.exists()})")
            if demo_outputs_dir.exists():
                print(f"[LLM] Also searched recursively in: {demo_outputs_dir.relative_to(base_dir)}")
        
        if not segmentation_file or not segmentation_file.exists():
            return {
                'success': False,
                'error': f'Segmentation predictions not found. Searched paths:\n' + 
                         '\n'.join([f'  - {p.relative_to(base_dir)}' for p in seg_paths])
            }
        
        print(f"[LLM] Using segmentation-only mode (no tracking)")
        
        # 查找视频帧（从分割输出目录或原始视频）
        # Try multiple possible locations for frames
        frames_dir = None
        possible_frame_dirs = [
            base_dir / "segmentation" / "demo_outputs" / "sample_frames",
            base_dir / "segmentation" / "demo_outputs" / video_name / "sample_frames",
            base_dir / "tracking" / "results" / video_name / "video_frames",  # Fallback to tracking dir if exists
        ]
        
        for test_dir in possible_frame_dirs:
            if test_dir.exists():
                frame_files = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png"))
                if frame_files:
                    frames_dir = test_dir
                    print(f"[LLM] Found video frames: {frames_dir.relative_to(base_dir)} ({len(frame_files)} frames)")
                    break
        
        # If no frames found, we'll use None and let the exporter handle it
        if not frames_dir:
            print(f"[LLM] Warning: No video frames directory found, will use default dimensions")
            frames_dir = base_dir / "segmentation" / "demo_outputs" / "sample_frames"  # Use as placeholder
        
        # 创建导出器
        exporter = OptimizedVideoStateExporter(
            video_name=video_name,
            sampling_interval=sampling_interval,
            event_detection=enable_events
        )
        
        # 导出状态
        # 确保输出目录使用绝对路径
        output_dir = Path(LLMConfig.OUTPUT_DIR)
        if not output_dir.is_absolute():
            output_dir = base_dir / output_dir
        output_file = output_dir / f"{video_name}_state.json"
        
        # 使用分割数据导出（不再需要追踪）
        try:
            print(f"[LLM] Mode: Segmentation only (no tracking)")
            print(f"[LLM] Using segmentation file: {segmentation_file}")
            print(f"[LLM] Using frames directory: {frames_dir}")
            
            # Get FPS from segmentation file if available
            seg_data = np.load(segmentation_file, allow_pickle=True)
            if 'fps' in seg_data:
                fps = float(seg_data['fps'])
                print(f"[LLM] Using FPS from segmentation file: {fps}")

            # 使用 13-class 分割导出；或仅 phase 所需的最小特征（快）
            if use_cv_assist:
                state_data = exporter.export_from_segmentation_only(
                    segmentation_predictions_path=segmentation_file,
                    video_frames_dir=frames_dir,
                    fps=fps
                )
                if state_data is not None:
                    state_data['export_profile'] = 'full'
                    state_data['cv_assist_export'] = True
            else:
                exporter_light = OptimizedVideoStateExporter(
                    video_name=video_name,
                    sampling_interval=sampling_interval,
                    event_detection=False
                )
                state_data = exporter_light.export_from_segmentation_phase_only(
                    segmentation_predictions_path=segmentation_file,
                    video_frames_dir=frames_dir,
                    fps=fps
                )
            
            if state_data is None:
                return {
                    'success': False,
                    'error': 'Export method returned None. This may indicate:\n1. Empty segmentation results\n2. Processing error. Check console for details.'
                }
            
            # 保存（使用 NumpyEncoder 处理 numpy 类型，与 state_exporter_optimized.py 保持一致）
            output_file.parent.mkdir(parents=True, exist_ok=True)
            from llm.state_exporter_optimized import NumpyEncoder
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(state_data, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
            
            print(f"[LLM] State exported to: {output_file}")
            
            return {
                'success': True,
                'state_file': str(output_file),
                'frames_count': state_data.get('total_frames', 0) if state_data else 0,
                'sampled_frames': len(state_data.get('frames', [])) if state_data else 0
            }
        except Exception as e:
            import traceback
            error_msg = f"Export failed: {str(e)}\n{traceback.format_exc()}"
            print(f"[LLM] Error: {error_msg}")
            return {
                'success': False,
                'error': error_msg
            }
        
    except Exception as e:
        import traceback
        return {
            'success': False,
            'error': f"{str(e)}\n{traceback.format_exc()}"
        }


def ask_question_for_frame(
    state_file: str,
    question: str,
    frame_index: Optional[int] = None,
    time_seconds: Optional[float] = None,
    video_state: Optional[Dict] = None
) -> Dict[str, any]:
    """
    对视频帧提问
    
    Args:
        state_file: 视频状态 JSON 文件路径（如果提供了video_state，此参数仅用于日志）
        question: 用户问题
        frame_index: 帧索引（可选）
        time_seconds: 时间（秒）（可选）
        video_state: 缓存的视频状态字典（可选，如果提供则跳过文件读取，提高性能）
    
    Returns:
        Dict 包含:
            - success: bool
            - answer: str
            - frame_index: int
            - frame_path: str
            - tokens_used: int
            - error: Optional[str]
    """
    try:
        # 验证 API key
        if not LLMConfig.validate():
            return {
                'success': False,
                'error': 'OpenAI API key not configured. Please set OPENAI_API_KEY in .env file'
            }
        
        # 加载视频状态（如果提供了缓存的video_state，直接使用；否则从文件读取）
        if video_state is None:
            with open(state_file, 'r', encoding='utf-8') as f:
                video_state = json.load(f)
        
        # 兼容不同的键名：video_id 或 video_name
        video_name = video_state.get('video_id') or video_state.get('video_name')
        if not video_name:
            return {
                'success': False,
                'error': 'Video state file missing video_id or video_name field'
            }
        
        fps = video_state.get('fps', 15.0)
        total_frames = video_state.get('total_frames', 0)
        frames = video_state.get('frames', [])
        
        # 获取sample_frames文件夹路径
        llm_dir = Path(__file__).parent
        base_dir = llm_dir.parent
        sample_frames_dir = base_dir / "segmentation" / "demo_outputs" / "sample_frames"
        
        # 读取sample_frames文件夹中的所有frame文件，按文件名排序
        sample_frame_files = []
        if sample_frames_dir.exists():
            sample_frame_files = sorted(sample_frames_dir.glob("frame_*.png")) + sorted(sample_frames_dir.glob("frame_*.jpg"))
            print(f"[LLM] Found {len(sample_frame_files)} sample frames in {sample_frames_dir}")
        
        # 智能帧选择：识别用户问的是"第几秒"，直接对应到sample_frames文件夹中的第几个文件
        import re
        question_lower = question.lower()
        selected_second = None  # 用户问的是第几秒（1-based）
        selected_frame_file = None  # 对应的frame文件
        
        # 如果明确指定了 frame_index 或 time_seconds，优先使用
        if frame_index is not None:
            # 如果指定了frame_index，尝试在sample_frames中找到对应的文件
            if sample_frame_files:
                # frame_index是原始视频的frame_idx，需要找到对应的文件
                # 由于segmentation每秒1帧，可以通过frame_index计算是第几秒
                if frames:
                    for f in frames:
                        if f['frame_idx'] == frame_index:
                            # 找到对应的秒数
                            selected_second = int(f.get('t', 0)) + 1  # 转换为1-based
                            break
                if selected_second is None:
                    # 如果找不到，使用默认逻辑
                    selected_second = int(frame_index / fps) + 1 if fps > 0 else 1
            else:
                selected_second = 1  # 默认使用第1秒
        elif time_seconds is not None:
            selected_second = int(time_seconds) + 1  # 转换为1-based（第X秒）
        else:
            # 智能解析自然语言：识别用户问的是"第几秒"
            # 中文数字映射
            chinese_numbers = {
                '一': 1, '二': 2, '三': 3, '四': 4, '五': 5,
                '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
                '十一': 11, '十二': 12, '十三': 13, '十四': 14, '十五': 15,
                '十六': 16, '十七': 17, '十八': 18, '十九': 19, '二十': 20,
            }
            
            # 英文序数词映射
            ordinal_words = {
                'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5,
                'sixth': 6, 'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10,
            }
            
            # 1. 匹配"第X秒"格式
            match = re.search(r'第\s*([一二三四五六七八九十百]+|\d+)\s*秒', question)
            if match:
                num_str = match.group(1)
                if num_str in chinese_numbers:
                    selected_second = chinese_numbers[num_str]
                else:
                    selected_second = int(num_str)
                print(f"[LLM] User specified: {match.group(0)} -> 第{selected_second}秒")
            
            # 2. 匹配英文序数词+second（first second, fifth second等）
            if selected_second is None:
                match = re.search(r'\b(' + '|'.join(ordinal_words.keys()) + r'|(\d+)(?:st|nd|rd|th))\s+\w*\s*second', question_lower)
                if match:
                    if match.group(1) in ordinal_words:
                        selected_second = ordinal_words[match.group(1)]
                    else:
                        selected_second = int(match.group(2))
                    print(f"[LLM] User specified: {match.group(0)} -> 第{selected_second}秒")
            
            # 3. 匹配数字+时间单位（5 second, 10s, 15秒等）
            if selected_second is None:
                time_patterns = [
                    r'(\d+)\s*second',      # "15 second"
                    r'(\d+)\s*s\b',         # "15s"
                    r'(\d+)\s*秒',          # "15秒"
                    r'at\s*(\d+)\s*second', # "at 15 second"
                    r'at\s*(\d+)\s*s\b',    # "at 15s"
                ]
                for pattern in time_patterns:
                    match = re.search(pattern, question_lower)
                    if match:
                        selected_second = int(match.group(1))
                        print(f"[LLM] User specified time: {selected_second}s -> 第{selected_second}秒")
                        break
            
            # 4. 特殊关键词
            if selected_second is None:
                if re.search(r'first\s+\w*\s*second|第一秒', question_lower):
                    selected_second = 1
                    print(f"[LLM] Smart selection: First second -> 第1秒")
                elif 'last second' in question_lower or '最后一秒' in question:
                    # 计算最后一秒对应的秒数
                    if total_frames > 0 and fps > 0:
                        selected_second = int(total_frames / fps)
                        print(f"[LLM] Smart selection: Last second -> 第{selected_second}秒 (Total frames: {total_frames}, FPS: {fps})")
                    else:
                        selected_second = 1
                else:
                    # 默认使用最后一秒 (User request)
                    # 优先使用 duration_s (从 JSON 中获取)，因为 total_frames 可能是采样后的帧数
                    duration_s = video_state.get('duration_s')
                    if duration_s:
                        selected_second = int(duration_s)
                        print(f"[LLM] Default: Last second -> 第{selected_second}秒 (Derived from duration: {duration_s}s)")
                    elif total_frames > 0 and fps > 0:
                        # Fallback: 如果没有 duration_s，尝试用 total_frames / fps (假设没有采样)
                        selected_second = int(total_frames / fps)
                        print(f"[LLM] Default: Last second -> 第{selected_second}秒 (Derived from frames/fps)")
                    else:
                        selected_second = 1
                        print(f"[LLM] Default: 第1秒 (Unknown duration)")
        
        # 计算目标帧索引
        # 逻辑修正：selected_second 是第几秒（1-based），需要转换为对应的帧索引
        # 假设 FPS=5，第1秒对应 frame 0-4，第2秒对应 frame 5-9...
        # 我们取每秒的中间帧或起始帧作为代表
        if selected_second is not None:
            # 目标时间点（秒）
            target_time_point = float(selected_second - 1)
            
            # 计算对应的帧索引：time * fps
            calculated_frame_idx = int(target_time_point * fps)
            
            # 确保不超出范围
            if total_frames > 0:
                calculated_frame_idx = min(calculated_frame_idx, total_frames - 1)
            
            selected_frame_idx = calculated_frame_idx
            
            # 尝试找到对应的采样帧文件（用于显示）
            # sample_frames 目录下的文件通常是 frame_XXXXX.jpg
            # 我们需要找到最接近 calculated_frame_idx 的文件
            selected_frame_file = None
            if sample_frame_files:
                # 寻找 frame_idx 最接近的文件
                best_diff = float('inf')
                for f in sample_frame_files:
                    match = re.search(r'frame_(\d+)', f.name)
                    if match:
                        f_idx = int(match.group(1))
                        diff = abs(f_idx - calculated_frame_idx)
                        if diff < best_diff:
                            best_diff = diff
                            selected_frame_file = f
                
                if selected_frame_file:
                    print(f"[LLM] Selected frame file: {selected_frame_file.name} (closest to frame {calculated_frame_idx})")
            
            print(f"[LLM] Selected time: {selected_second}s -> Frame {selected_frame_idx}")
        else:
            selected_frame_idx = 0
            print(f"[LLM] Warning: Could not determine time, defaulting to frame 0")
        
        print(f"[LLM] Asking question for frame {selected_frame_idx} (第{selected_second}秒)")
        print(f"[LLM] Question: {question}")
        print(f"[LLM] Using JSON data only (no images sent to LLM)")
        
        # 计算目标时间（秒）- 直接使用selected_second（因为segmentation每秒1帧）
        # 第1秒 = 0.0s, 第2秒 = 1.0s, 第3秒 = 2.0s...
        target_time = float(selected_second - 1) if selected_second is not None else None
        
        print(f"[LLM] Target time: {target_time:.1f}s (第{selected_second}秒, frame {selected_frame_idx})")
        
        # 智能检测：用户是否请求视觉描述
        use_vision_mode = _detect_visual_description_request(question)
        
        if use_vision_mode:
            print(f"[LLM] ✓ Visual description request detected - switching to {LLMConfig.VISION_MODEL_NAME}")
            print(f"[LLM] Will send original video frame (not segmentation overlay) for anatomical analysis")
        
        # 调用 LLM
        interpreter = OptimizedLLMInterpreter()
        
        # 准备帧图像路径（如果需要视觉分析）：优先 sample_frames_original 原帧
        frame_paths_to_send = []
        if use_vision_mode and selected_frame_file and selected_frame_file.exists():
            vlm_frame = _vlm_frame_path_from_overlay_sample(selected_frame_file)
            frame_paths_to_send = [vlm_frame] if vlm_frame.exists() else []
        
        # 调用 answer_question 方法
        response = interpreter.answer_question(
            question=question,
            video_state=video_state,
            frame_image_paths=frame_paths_to_send,
            target_time=target_time,
            use_vision=use_vision_mode
        )
        
        print(f"[LLM] Answer generated ({response.get('token_usage', {}).get('total_tokens', 0)} tokens)")
        
        # 获取 token 使用量（兼容不同的返回格式）
        tokens_used = 0
        if 'token_usage' in response:
            tokens_used = response['token_usage'].get('total_tokens', 0)
        elif 'tokens_used' in response:
            tokens_used = response['tokens_used']
        
        # 为前端显示提取参考帧（从sample_frames文件夹中）
        frame_path_for_display = None
        try:
            llm_dir = Path(__file__).parent
            base_dir = llm_dir.parent
            
            # 确保cache_dir是绝对路径
            cache_dir = base_dir / LLMConfig.CACHE_DIR
            cache_dir.mkdir(parents=True, exist_ok=True)
            
            # 使用 sample_frames 叠加图供前端/报告展示（与 VLM 输入原帧分离）
            if selected_frame_file and selected_frame_file.exists():
                rel_path = selected_frame_file.relative_to(base_dir)
                frame_path_for_display = f"/images/{rel_path.as_posix()}"
                print(f"[LLM] Reference frame for display (overlay): {frame_path_for_display}")
            else:
                print(f"[LLM] Warning: Selected frame file not found: {selected_frame_file}")
        except Exception as e:
            print(f"[LLM] Warning: Could not extract reference frame for display: {e}")
            frame_path_for_display = None
        
        return {
            'success': True,
            'answer': response.get('answer', response.get('interpretation', '')),
            'frame_index': selected_frame_idx,
            'frame_path': frame_path_for_display,  # 叠加采样帧 URL（展示）；VLM 已改用 sample_frames_original
            'tokens_used': tokens_used
        }
        
    except Exception as e:
        import traceback
        return {
            'success': False,
            'error': f"{str(e)}\n{traceback.format_exc()}"
        }


def ask_question_for_image(
    image_path: str,
    segmentation_result: Optional[str],
    question: str
) -> Dict[str, any]:
    """
    对单张图像提问（仅使用 JSON 数据，不发送图像）
    
    Args:
        image_path: 图像路径（已弃用，不再使用）
        segmentation_result: 分割结果图像路径（已弃用，不再使用）
        question: 用户问题
    
    Returns:
        Dict 包含:
            - success: bool
            - answer: str
            - tokens_used: int
            - error: Optional[str]
    """
    try:
        # 验证 API key
        if not LLMConfig.validate():
            return {
                'success': False,
                'error': 'OpenAI API key not configured'
            }
        
        # 调用 LLM（对于图像，创建一个简单的视频状态，但不发送图像）
        interpreter = OptimizedLLMInterpreter()
        
        # 智能检测：用户是否请求视觉描述
        use_vision_mode = _detect_visual_description_request(question)
        
        if use_vision_mode:
            print(f"[LLM] ✓ Visual description request detected - switching to {LLMConfig.VISION_MODEL_NAME}")
        
        # 为单张图像创建简化的视频状态
        simple_video_state = {
            'video_id': Path(image_path).stem,
            'fps': 1.0,
            'total_frames': 1,
            'sampled_frames': 1,
            'frames': [{
                'frame_idx': 0,
                't': 0.0,
                'has_segmentation': segmentation_result is not None
            }],
            'events': [],
            'global_stats': {}
        }
        
        # 准备图像路径（如果需要视觉分析）
        frame_paths_to_send = []
        if use_vision_mode and Path(image_path).exists():
            frame_paths_to_send = [Path(image_path)]
        
        # 调用 answer_question 方法
        response = interpreter.answer_question(
            question=question,
            video_state=simple_video_state,
            frame_image_paths=frame_paths_to_send,
            target_time=None,
            use_vision=use_vision_mode
        )
        
        # 获取 token 使用量
        tokens_used = 0
        if 'token_usage' in response:
            tokens_used = response['token_usage'].get('total_tokens', 0)
        elif 'tokens_used' in response:
            tokens_used = response['tokens_used']
        
        return {
            'success': True,
            'answer': response.get('answer', response.get('interpretation', '')),
            'tokens_used': tokens_used
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }


if __name__ == "__main__":
    # 测试代码
    print("LLM API module loaded successfully")
    if LLMConfig.validate():
        print("OpenAI API key configured")
    else:
        print("OpenAI API key NOT configured")

