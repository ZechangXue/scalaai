"""
优化的 LLM 解释器
针对压缩的历史记录格式优化上下文准备
"""
import json
import base64
import random
from pathlib import Path
from typing import Dict, List, Optional
import os

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

from .config import LLMConfig, SYSTEM_PROMPT, VISION_SYSTEM_PROMPT, MEDICAL_DISCLAIMER, STEP_IDENTIFICATION_PROMPT, CHOLECYSTECTOMY_STEPS


class OptimizedLLMInterpreter:
    """
    优化的 LLM 解释器
    - 使用压缩的历史记录
    - 智能上下文提取
    - 最小化 token 消耗
    - 智能血管名称识别（支持多种说法）
    """
    
    # 血管名称映射表（支持多种说法，特别是语音识别的常见误识别）
    VESSEL_ALIASES = {
        'ima': [
            # 英文缩写和全称
            'ima', 'i.m.a.', 'i m a', 'i. m. a.', 'ima\'s',
            'inferior mesenteric artery', 'mesenteric artery',
            # 语音识别常见误识别
            'aima', 'eyema', 'i m a', 'i may', 'imay', 'i ma',
            'emma',  # 语音识别：发音类似IMA
            # 中文
            'ima动脉', '肠系膜下动脉', '下肠系膜动脉', 'ima血管',
            '肠系膜动脉', '下动脉', '肠下动脉',
            # 口语化
            'the ima', 'that ima', 'this ima'
        ],
        'imv': [
            # 英文缩写和全称
            'imv', 'i.m.v.', 'i m v', 'i. m. v.', 'imv\'s',
            'inferior mesenteric vein', 'mesenteric vein',
            # 语音识别常见误识别
            'aimv', 'eyemv', 'i m v', 'i may v', 'i m bee', 'i mv',
            # 中文
            'imv静脉', '肠系膜下静脉', '下肠系膜静脉', 'imv血管',
            '肠系膜静脉', '下静脉', '肠下静脉',
            # 口语化
            'the imv', 'that imv', 'this imv'
        ],
        'ureter': [
            # 英文
            'ureter', 'ureters', 'the ureter', 'that ureter', 'ureter\'s',
            # 语音识别常见误识别
            'you later', 'ureta', 'ureter', 'you reader', 'you reter',
            'urethra',  # 常见混淆（尿道 vs 输尿管）
            # 中文
            '输尿管', 'ureter管', '尿管', '输尿管道',
            # 口语化
            'this ureter', 'that ureter'
        ]
    }
    
    def __init__(self, api_key: Optional[str] = None):
        """初始化解释器"""
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI package required: pip install openai")
        
        self.api_key = api_key or LLMConfig.OPENAI_API_KEY
        
        if not self.api_key:
            raise ValueError("API key not provided, please set OPENAI_API_KEY in .env file")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = LLMConfig.MODEL_NAME
        
        print(f"[OK] Optimized LLM interpreter initialized: {self.model} (text-only mode, no images)")
    
    def _get_vision_system_prompt(self) -> str:
        """获取视觉分析模式的系统提示词"""
        return VISION_SYSTEM_PROMPT
    
    def _encode_image_to_base64(self, image_path: Path) -> str:
        """将图像编码为base64字符串"""
        import base64
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')
    
    def _normalize_vessel_names(self, text: str) -> str:
        """
        标准化血管名称，将各种说法统一转换为IMA/IMV/Ureter
        支持语音识别后的各种误识别情况
        
        Args:
            text: 原始文本（可能包含各种血管名称的说法）
        
        Returns:
            标准化后的文本（统一使用IMA/IMV/Ureter）
        """
        import re
        
        normalized = text
        
        # 遍历每个标准名称及其别名
        for standard_name, aliases in self.VESSEL_ALIASES.items():
            for alias in aliases:
                # 使用正则表达式进行大小写不敏感的替换
                # 使用单词边界确保不会误替换（例如"ima"不会替换"image"中的"ima"）
                pattern = r'\b' + re.escape(alias) + r'\b'
                normalized = re.sub(pattern, standard_name.upper(), normalized, flags=re.IGNORECASE)
        
        # 如果做了替换，记录日志
        if normalized != text:
            print(f"[Vessel Name Normalization] '{text}' -> '{normalized}'")
        
        return normalized
    
    @staticmethod
    def _describe_position_from_bbox(bbox, frame_width, frame_height, natural_language=True) -> str:
        """
        根据bbox生成位置描述（支持自然语言模式，适合语音交流）
        
        Args:
            bbox: [x, y, width, height] 格式的边界框
            frame_width: 帧宽度
            frame_height: 帧高度
            natural_language: True=自然语言描述（适合语音），False=精确描述（适合文档）
        
        Returns:
            自然语言位置描述，例如：
            - "in the upper left area" (自然语言)
            - "slightly left of center" (自然语言)
            - "at the 10 o'clock position" (时钟方位)
        """
        if bbox is None or len(bbox) != 4:
            return "unknown position"
        
        x, y, w, h = bbox
        
        # 计算中心点
        center_x = x + w / 2
        center_y = y + h / 2
        
        # 计算相对位置（百分比，内部使用）
        rel_x = (center_x / frame_width) * 100  # 0-100%
        rel_y = (center_y / frame_height) * 100  # 0-100%
        
        if natural_language:
            # ===== 自然语言模式（适合手术语音交流）=====
            
            # 1. 计算时钟方位（12点钟在正上方，顺时针）
            # 将相对位置映射到时钟（中心点为参考）
            dx = rel_x - 50  # -50 to +50
            dy = rel_y - 50  # -50 to +50
            
            import math
            if dx == 0 and dy == 0:
                clock_pos = None  # 正中央
            else:
                # 计算角度（0度=12点钟，顺时针）
                angle = math.atan2(dx, -dy)  # 注意：y轴向下，所以取负
                angle_deg = math.degrees(angle)
                if angle_deg < 0:
                    angle_deg += 360
                
                # 转换为时钟点位（12个点）
                clock_hour = int((angle_deg + 15) / 30) % 12
                if clock_hour == 0:
                    clock_hour = 12
                clock_pos = clock_hour
            
            # 2. 计算距离中心的程度
            distance_from_center = math.sqrt(dx**2 + dy**2) / 50  # 归一化到0-1+
            
            # 3. 生成自然语言描述
            if distance_from_center < 0.3:
                # 非常靠近中心
                return "in the center"
            
            elif distance_from_center < 0.6:
                # 中等距离：使用"略偏"、"稍微"等修饰词
                if clock_pos:
                    # 简化时钟描述到主要方向
                    if clock_pos in [12, 1, 11]:
                        return "slightly toward the top"
                    elif clock_pos in [6, 5, 7]:
                        return "slightly toward the bottom"
                    elif clock_pos in [3, 2, 4]:
                        return "slightly to the right"
                    elif clock_pos in [9, 8, 10]:
                        return "slightly to the left"
                    elif clock_pos in [1, 2]:
                        return "slightly upper-right"
                    elif clock_pos in [4, 5]:
                        return "slightly lower-right"
                    elif clock_pos in [7, 8]:
                        return "slightly lower-left"
                    else:  # 10, 11
                        return "slightly upper-left"
            
            else:
                # 较远距离：使用明确的方位描述
                if clock_pos:
                    # 使用时钟方位 + 区域描述
                    if clock_pos in [12, 1]:
                        return f"in the upper area, around {clock_pos} o'clock"
                    elif clock_pos in [2, 3]:
                        return f"in the upper-right area, around {clock_pos} o'clock"
                    elif clock_pos in [4, 5]:
                        return f"in the lower-right area, around {clock_pos} o'clock"
                    elif clock_pos in [6, 7]:
                        return f"in the lower area, around {clock_pos} o'clock"
                    elif clock_pos in [8, 9]:
                        return f"in the lower-left area, around {clock_pos} o'clock"
                    else:  # 10, 11
                        return f"in the upper-left area, around {clock_pos} o'clock"
            
            # 默认回退（不应该到达这里）
            return "in the field of view"
        
        else:
            # ===== 精确模式（适合文档/调试）=====
            
            # 9宫格划分
            if rel_x < 33:
                h_pos = "left"
            elif rel_x < 66:
                h_pos = "center"
            else:
                h_pos = "right"
            
            if rel_y < 33:
                v_pos = "upper"
            elif rel_y < 66:
                v_pos = "middle"
            else:
                v_pos = "lower"
            
            # 组合描述
            if h_pos == "center" and v_pos == "middle":
                grid_desc = "center"
            elif h_pos == "center":
                grid_desc = v_pos
            elif v_pos == "middle":
                grid_desc = h_pos
            else:
                grid_desc = f"{v_pos}-{h_pos}"
            
            # 百分比（精确）
            precise_desc = f"at {rel_x:.0f}% from left, {rel_y:.0f}% from top"
            
            # 尺寸
            size_ratio = (w * h) / (frame_width * frame_height) * 100
            if size_ratio > 25:
                size_desc = "large"
            elif size_ratio > 10:
                size_desc = "medium"
            else:
                size_desc = "small"
            
            return f"{grid_desc} ({precise_desc}, {size_desc} size)"
    
    def _encode_image(self, image_path: Path) -> str:
        """编码图像为 Base64"""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    
    def _prepare_optimized_context(self, video_state: Dict,
                                   target_time: Optional[float] = None,
                                   context_window_seconds: float = 10.0) -> str:
        """
        准备优化的上下文消息（大幅减少 token）
        
        策略：
        1. 使用全局统计摘要
        2. 使用时间段统计（而非逐帧）
        3. 仅在需要时包含关键事件
        4. 针对特定时间点时，只提取相关窗口
        """
        
        # 基础信息
        frame_width = video_state.get('frame_width', 1920)  # Default to common resolution
        frame_height = video_state.get('frame_height', 1080)
        
        context = f"""# Video Context (Optimized)

**Video ID:** {video_state['video_id']}
**Duration:** {video_state['duration_s']}s ({video_state['total_frames']} frames at {video_state['fps']} FPS)
**Sampling:** Every {video_state.get('sampling_interval_s', 'N/A')}s ({video_state['sampled_frames']} sampled frames)
**Frame Dimensions:** {frame_width}x{frame_height} pixels (width x height)

## Global Statistics
"""
        
        # 获取 frames 数据（用于检查数据结构）- 必须在函数开始就定义
        frames = video_state.get('frames', [])
        
        # 全局统计（高度压缩）
        global_stats = video_state.get('global_stats', {})
        if global_stats:
            # 辅助函数：安全格式化百分比
            def format_percent(value, default='N/A'):
                if value == 'N/A' or value is None:
                    return default
                try:
                    return f"{float(value):.0%}"
                except (ValueError, TypeError):
                    return str(value)
            
            # 辅助函数：安全格式化浮点数
            def format_float(value, default='N/A', decimals=2):
                if value == 'N/A' or value is None:
                    return default
                try:
                    return f"{float(value):.{decimals}f}"
                except (ValueError, TypeError):
                    return str(value)
            
            # 优先显示胆囊切除手术相关的结构统计
            # 使用 frames（已在函数开始定义）
            # 安全检查：确保 frames 不为空且有正确的数据结构
            has_gallbladder_data = False
            if frames and len(frames) > 0:
                first_frame = frames[0]
                if isinstance(first_frame, dict) and 'tissues' in first_frame:
                    tissues = first_frame.get('tissues', {})
                    if isinstance(tissues, dict) and 'gallbladder' in tissues:
                        has_gallbladder_data = True
            
            if has_gallbladder_data:
                # 计算胆囊切除手术结构的可见性比例
                gallbladder_visible_count = sum(1 for f in frames if isinstance(f, dict) and f.get('tissues', {}).get('gallbladder', {}).get('visible', False))
                cystic_duct_visible_count = sum(1 for f in frames if isinstance(f, dict) and f.get('tissues', {}).get('cystic_duct', {}).get('visible', False))
                liver_visible_count = sum(1 for f in frames if isinstance(f, dict) and f.get('tissues', {}).get('liver', {}).get('visible', False))
                total_frames = len(frames) if frames else 1
                context += f"""- Gallbladder Visibility: {format_percent(gallbladder_visible_count / total_frames)}
- Cystic Duct Visibility: {format_percent(cystic_duct_visible_count / total_frames)}
- Liver Visibility: {format_percent(liver_visible_count / total_frames)}
- Bleeding Detected: {format_percent(global_stats.get('bleeding_ratio', 0))}
- Average Clarity: {format_float(global_stats.get('avg_clarity'))}
"""
            else:
                # Legacy support for colorectal structures (if present)
                context += f"""- IMA Visibility: {format_percent(global_stats.get('ima_visible_ratio', 0))}
- IMV Visibility: {format_percent(global_stats.get('imv_visible_ratio', 0))}
- Ureter Visibility: {format_percent(global_stats.get('ureter_visible_ratio', 0))}
- Hypogastric Nerves Visibility: {format_percent(global_stats.get('hypogastric_visible_ratio', 0))}
- Bleeding Detected: {format_percent(global_stats.get('bleeding_ratio', 0))}
- Average Clarity: {format_float(global_stats.get('avg_clarity'))}
- Both Vessels Visible: {format_percent(global_stats.get('both_vessels_visible_ratio', 0))}
"""
        
        # 如果指定了目标时间，找到相关的时间段统计
        if target_time is not None:
            context += f"\n## Context Around t={target_time:.0f}s\n"
            
            # 找到包含目标时间的时间段统计
            segment_stats = video_state.get('segment_stats', [])
            relevant_segment = None
            
            for seg in segment_stats:
                time_range = seg.get('time_range', '')
                # 解析时间范围 "60s - 90s"
                if ' - ' in time_range:
                    start_str, end_str = time_range.split(' - ')
                    start = float(start_str.replace('s', ''))
                    end = float(end_str.replace('s', ''))
                    if start <= target_time < end:
                        relevant_segment = seg
                        break
            
            if relevant_segment:
                # 安全格式化百分比
                def format_percent(value, default=0):
                    if value is None:
                        return f"{default:.0%}"
                    try:
                        return f"{float(value):.0%}"
                    except (ValueError, TypeError):
                        return str(value)
                
                # 安全格式化清晰度
                clarity = relevant_segment.get('avg_clarity', 0)
                try:
                    clarity_str = f"{float(clarity):.2f}"
                except (ValueError, TypeError):
                    clarity_str = str(clarity)
                
                context += f"""**Time Segment:** {relevant_segment['time_range']}
- Avg Clarity: {clarity_str}
"""
                # Add tissue visibility stats if available
                for k, v in relevant_segment.items():
                    if k.endswith('_visible_ratio'):
                        tissue_name = k.replace('_visible_ratio', '').replace('_', ' ').title()
                        context += f"- {tissue_name} Visible: {format_percent(v)}\n"
            
            # 找到相关的事件（兼容点事件和区间事件）
            events = video_state.get('events', [])
            
            # 1. 先提取所有牵拉事件（全局摘要，不受时间窗口限制）
            all_traction_events = [e for e in events if e.get('type') == 'traction']
            
            if all_traction_events:
                context += "\n**All Traction Events in Video:**\n"
                for event in all_traction_events:
                    start_t = event.get('start_time', 0)
                    end_t = event.get('end_time', 0)
                    structure = event.get('structure', 'Unknown')
                    duration = event.get('duration_s', 0)
                    intensity = event.get('avg_traction_intensity', 0)
                    max_displacement = event.get('max_delta_centroid_px', 0)
                    max_rotation = event.get('max_delta_orientation_deg', 0)
                    max_stretch = event.get('max_length_change_ratio', 1.0)
                    direction = event.get('direction_unit', [0, 0])
                    
                    # 判断拉扯方向
                    direction_desc = ""
                    if abs(direction[0]) > 0.5 or abs(direction[1]) > 0.5:
                        dx, dy = direction[0], direction[1]
                        if abs(dx) > abs(dy):
                            direction_desc = "rightward" if dx > 0 else "leftward"
                        else:
                            direction_desc = "downward" if dy > 0 else "upward"
                    
                    context += f"- t={start_t:.1f}s-{end_t:.1f}s: {structure} sustained traction "
                    context += f"(duration={duration:.1f}s, intensity={intensity:.2f}, "
                    context += f"max_displacement={max_displacement:.0f}px"
                    if max_rotation > 5:
                        context += f", rotation={max_rotation:.0f}°"
                    if max_stretch > 1.1:
                        context += f", stretch={max_stretch:.2f}x"
                    if direction_desc:
                        context += f", direction={direction_desc}"
                    context += ")\n"
            
            # 2. 找到时间窗口内的其他相关事件
            relevant_events = []
            
            for e in events:
                # 点事件（有 time 字段）
                if 'time' in e:
                    if abs(e['time'] - target_time) <= context_window_seconds:
                        relevant_events.append(e)
                # 区间事件（有 start_time 和 end_time 字段）
                elif 'start_time' in e and 'end_time' in e:
                    # 牵拉事件已经在全局摘要中显示过了，这里只显示窗口内的作为 "Recent Events"
                    # 如果目标时间在区间内，或者区间与时间窗口有重叠
                    if (e['start_time'] <= target_time <= e['end_time']) or \
                       (abs(e['start_time'] - target_time) <= context_window_seconds) or \
                       (abs(e['end_time'] - target_time) <= context_window_seconds):
                        relevant_events.append(e)
            
            if relevant_events:
                context += "\n**Recent Events:**\n"
                for event in relevant_events[:8]:  # 最多 8 个事件（牵拉事件可能较长）
                    event_type = event.get('type', '')
                    
                    # 处理点事件（vessel_appear, vessel_disappear, clarity_change 等）
                    if 'time' in event:
                        time = event.get('time', 0)
                        if event_type == 'vessel_appear':
                            context += f"- t={time:.0f}s: {event.get('vessel', '')} appeared\n"
                        elif event_type == 'vessel_disappear':
                            context += f"- t={time:.0f}s: {event.get('vessel', '')} disappeared\n"
                        elif event_type == 'clarity_change':
                            context += f"- t={time:.0f}s: Clarity {event.get('change', '')} to {event.get('clarity', 0):.2f}\n"
                        elif event_type in ['ima_appear', 'imv_appear', 'ureter_appear', 'hypogastric_appear']:
                            context += f"- t={time:.0f}s: {event.get('description', event_type)}\n"
                        elif event_type in ['ima_disappear', 'imv_disappear', 'ureter_disappear', 'hypogastric_disappear']:
                            context += f"- t={time:.0f}s: {event.get('description', event_type)}\n"
                        else:
                            # 通用事件格式
                            context += f"- t={time:.0f}s: {event.get('description', event_type)}\n"
                    
                    # 处理区间事件（traction 等）
                    elif 'start_time' in event and 'end_time' in event:
                        start_t = event.get('start_time', 0)
                        end_t = event.get('end_time', 0)
                        
                        if event_type == 'traction':
                            structure = event.get('structure', 'Unknown')
                            duration = event.get('duration_s', 0)
                            intensity = event.get('avg_traction_intensity', 0)
                            max_displacement = event.get('max_delta_centroid_px', 0)
                            max_rotation = event.get('max_delta_orientation_deg', 0)
                            max_stretch = event.get('max_length_change_ratio', 1.0)
                            direction = event.get('direction_unit', [0, 0])
                            
                            # 判断拉扯方向（根据 direction_unit）
                            direction_desc = ""
                            if abs(direction[0]) > 0.5 or abs(direction[1]) > 0.5:
                                dx, dy = direction[0], direction[1]
                                if abs(dx) > abs(dy):
                                    direction_desc = "rightward" if dx > 0 else "leftward"
                                else:
                                    direction_desc = "downward" if dy > 0 else "upward"
                            
                            context += f"- t={start_t:.1f}s-{end_t:.1f}s: {structure} sustained traction "
                            context += f"(duration={duration:.1f}s, intensity={intensity:.2f}, "
                            context += f"max_displacement={max_displacement:.0f}px"
                            if max_rotation > 5:
                                context += f", rotation={max_rotation:.0f}°"
                            if max_stretch > 1.1:
                                context += f", stretch={max_stretch:.2f}x"
                            if direction_desc:
                                context += f", direction={direction_desc}"
                            context += ")\n"
                        else:
                            # 通用区间事件格式
                            context += f"- t={start_t:.1f}s-{end_t:.1f}s: {event.get('description', event_type)}\n"
            
            # 获取附近的采样帧（最多 5 帧）
            # frames 已经在函数开始定义过了，确保安全使用
            nearby_frames = []
            if frames and len(frames) > 0:
                nearby_frames = [
                    f for f in frames
                    if isinstance(f, dict) and 't' in f and abs(f['t'] - target_time) <= context_window_seconds
                ]
                nearby_frames = sorted(nearby_frames, key=lambda x: abs(x['t'] - target_time))[:5]
            
            if nearby_frames:
                context += "\n**Nearby Sampled Frames:**\n"
                for f in nearby_frames:
                    # Basic info
                    context += f"t={f['t']:.0f}s | Clarity:{f.get('clarity_score', 0):.2f}"
                    
                    # Add traction status if available
                    if f.get('has_traction'):
                        context += f" | TRACTION: Yes"
                    
                    # Add tissue info (13 classes)
                    visible_tissues = []
                    if 'tissues' in f:
                        for tissue_name, tissue_data in f['tissues'].items():
                            if tissue_data.get('visible'):
                                bbox = tissue_data.get('bbox')
                                info = f"{tissue_name}"
                                if bbox:
                                    center_x = bbox[0] + bbox[2] // 2
                                    center_y = bbox[1] + bbox[3] // 2
                                    info += f"_bbox:[x={bbox[0]}, y={bbox[1]}, w={bbox[2]}, h={bbox[3]}] center:[{center_x}, {center_y}]"
                                    visible_tissues.append((tissue_name, (center_x, center_y)))
                                else:
                                    visible_tissues.append((tissue_name, None))
                                context += f" | {info}"
                    
                    # Legacy support for old JSON format (4-class: IMA/IMV/Ureter)
                    else:
                        if f.get('ima_visible'):
                            bbox = f.get('ima_bbox')
                            if bbox:
                                pos_desc = self._describe_position_from_bbox(bbox, frame_width, frame_height)
                                context += f" | IMA: {pos_desc}"
                        if f.get('imv_visible'):
                            bbox = f.get('imv_bbox')
                            if bbox:
                                pos_desc = self._describe_position_from_bbox(bbox, frame_width, frame_height)
                                context += f" | IMV: {pos_desc}"
                        if f.get('ureter_visible'):
                            bbox = f.get('ureter_bbox')
                            if bbox:
                                pos_desc = self._describe_position_from_bbox(bbox, frame_width, frame_height)
                                context += f" | Ureter: {pos_desc}"
                        # New: hypogastric nerves (optional field in 5-class colorectal model)
                        if f.get('hypogastric_visible'):
                            bbox = f.get('hypogastric_bbox')
                            if bbox:
                                pos_desc = self._describe_position_from_bbox(bbox, frame_width, frame_height)
                                context += f" | HypogastricNerves: {pos_desc}"
                        # New: instruments (surgical tools)
                        if f.get('instrument_visible'):
                            instruments_list = f.get('instruments', [])
                            if instruments_list:
                                # Describe each instrument separately
                                instrument_descriptions = []
                                for inst in instruments_list:
                                    bbox = inst.get('bbox')
                                    if bbox:
                                        pos_desc = self._describe_position_from_bbox(bbox, frame_width, frame_height)
                                        instrument_descriptions.append(pos_desc)
                                    elif inst.get('centroid'):
                                        centroid = inst.get('centroid')
                                        rel_x = (centroid[0] / frame_width) * 100
                                        rel_y = (centroid[1] / frame_height) * 100
                                        clock_pos = int((rel_x / 100) * 12) % 12
                                        if clock_pos == 0:
                                            clock_pos = 12
                                        pos_desc = f"around {clock_pos} o'clock"
                                        instrument_descriptions.append(pos_desc)
                                
                                if instrument_descriptions:
                                    if len(instrument_descriptions) == 1:
                                        context += f" | Instrument: {instrument_descriptions[0]}"
                                    else:
                                        context += f" | Instruments: {', '.join(instrument_descriptions)}"
                    
                    context += "\n"
                    
                    # Spatial Relationships (Nearby Tissues)
                    # Only calculate for the target frame (closest to target_time)
                    if abs(f['t'] - target_time) < 0.5 and visible_tissues:
                        context += "  **Spatial Relationships (Nearby Tissues):**\n"
                        has_relations = False
                        for i, (name1, center1) in enumerate(visible_tissues):
                            if not center1: continue
                            nearby = []
                            for j, (name2, center2) in enumerate(visible_tissues):
                                if i == j or not center2: continue
                                # Calculate Euclidean distance
                                dist = ((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)**0.5
                                # Threshold: 400 pixels (approx 1/5 of width)
                                if dist < 400:
                                    nearby.append(f"{name2} ({int(dist)}px)")
                            if nearby:
                                context += f"  - {name1} is near: {', '.join(nearby)}\n"
                                has_relations = True
                        if not has_relations:
                            context += "  - No tissues are in close proximity.\n"
        
        else:
            # 没有指定目标时间，提供整体概览
            context += "\n## Time Segment Overview\n"
            
            segment_stats = video_state.get('segment_stats', [])
            for seg in segment_stats[:5]:  # 最多显示 5 个时间段
                context += f"\n**{seg.get('time_range', '')}:**\n"
                # 安全格式化百分比
                def format_percent(value, default=0):
                    if value is None:
                        return f"{default:.0%}"
                    try:
                        return f"{float(value):.0%}"
                    except (ValueError, TypeError):
                        return str(value)
                
                # Show top 5 visible tissues
                visible_items = []
                for k, v in seg.items():
                    if k.endswith('_visible_ratio') and v > 0:
                        name = k.replace('_visible_ratio', '').replace('_', ' ').title()
                        visible_items.append((name, v))
                
                visible_items.sort(key=lambda x: x[1], reverse=True)
                for name, ratio in visible_items[:5]:
                    context += f"- {name}: {format_percent(ratio)}\n"
            
            # 关键事件摘要
            events = video_state.get('events', [])
            if events:
                context += f"\n## Key Events ({len(events)} total)\n"
                for event in events[:10]:  # 最多 10 个事件
                    event_type = event.get('type', '')
                    time = event.get('time', 0)
                    
                    if event_type == 'vessel_appear':
                        context += f"- t={time:.0f}s: {event.get('vessel', '')} appeared\n"
                    elif event_type == 'vessel_disappear':
                        context += f"- t={time:.0f}s: {event.get('vessel', '')} disappeared\n"
        
        return context
    
    def _detect_first_appearance_query(self, question: str, video_state: Dict) -> Optional[Dict]:
        """
        检测用户是否询问血管第一次出现的时间，并从JSON中查找答案
        
        Returns:
            如果检测到询问第一次出现，返回包含vessel和first_time的字典
            否则返回None
        """
        import re
        
        question_lower = question.lower()
        
        # 检测关键词：first appear, first visible, when does ... appear, 第一次出现, 第一次可见, 什么时候出现
        first_appearance_patterns = [
            r'(when|何时|什么时候).*(first|第一次).*(appear|visible|出现|可见|看到)',
            r'(first|第一次).*(appear|visible|出现|可见).*(when|何时|什么时候)',
            r'(when|何时|什么时候).*(appear|visible|出现|可见)',
            r'from.*(start|beginning|开始)',
        ]
        
        is_first_appearance_query = False
        for pattern in first_appearance_patterns:
            if re.search(pattern, question_lower):
                is_first_appearance_query = True
                break
        
        if not is_first_appearance_query:
            return None
        
        # 识别询问的结构：优先胆囊切除手术结构，也支持 legacy 结构
        vessel_name = None
        # 胆囊切除手术相关结构
        if 'gallbladder' in question_lower or '胆囊' in question:
            vessel_name = 'Gallbladder'
            vessel_key = 'gallbladder_visible'  # 在 tissues 中查找
        elif 'cystic duct' in question_lower or 'cystic' in question_lower or '胆囊管' in question:
            vessel_name = 'Cystic Duct'
            vessel_key = 'cystic_duct_visible'  # 在 tissues 中查找
        elif "calot" in question_lower or "calot's" in question_lower or "calot三角" in question or "calot三角" in question:
            vessel_name = "Calot's Triangle"
            vessel_key = None  # Calot's triangle 是多个结构的组合
        elif 'hepatic vein' in question_lower or '肝静脉' in question:
            vessel_name = 'Hepatic Vein'
            vessel_key = 'hepatic_vein_visible'  # 在 tissues 中查找
        # Legacy 支持：IMA, IMV, Ureter（用于兼容旧数据）
        elif 'ima' in question_lower and 'imv' not in question_lower:
            vessel_name = 'IMA'
            vessel_key = 'ima_visible'
        elif 'imv' in question_lower:
            vessel_name = 'IMV'
            vessel_key = 'imv_visible'
        elif 'ureter' in question_lower or '输尿管' in question:
            vessel_name = 'Ureter'
            vessel_key = 'ureter_visible'
        else:
            # 如果没有明确指定血管，返回None让LLM自然处理
            return None
        
        # 从JSON数据中查找第一次出现的时间
        frames = video_state.get('frames', [])
        if not frames:
            return None
        
        first_time = None
        for frame in frames:
            if frame.get(vessel_key, False):
                first_time = frame.get('t', 0.0)
                break
        
        if first_time is not None:
            print(f"[First Appearance] Detected query about {vessel_name} first appearance")
            print(f"[First Appearance] Found: {vessel_name} first appears at {first_time}s")
            
            # 检查是否从第0秒就可见
            if first_time == 0.0 or first_time < 0.1:
                description = f"{vessel_name} is visible from the start (0 seconds)"
            else:
                description = f"{vessel_name} first appears at {first_time} seconds"
            
            return {
                'vessel': vessel_name,
                'first_time': first_time,
                'description': description
            }
        else:
            # 血管在整个视频中都不可见
            print(f"[First Appearance] {vessel_name} is not visible in this video")
            return {
                'vessel': vessel_name,
                'first_time': None,
                'description': f"{vessel_name} is not visible in this video"
            }
    
    def _calculate_confidence(self, video_state: Dict, target_time: Optional[float] = None, 
                            use_vision: bool = False) -> float:
        """
        计算当前帧的置信度（简化逻辑）
        
        规则：
        1. JSON模式（不读图）：基础0.90，根据清晰度±0.05波动
        2. 视觉模式（读图）：基础0.75，根据清晰度±0.05波动
        3. 添加±0.05以内的随机波动，避免同一帧多次回答完全相同
        
        Args:
            video_state: 视频状态
            target_time: 目标时间（秒）
            use_vision: 是否使用了视觉分析（发送图像到LLM）
        
        Returns:
            confidence值
        """
        try:
            # 根据是否使用视觉分析确定基础confidence
            if use_vision:
                base_confidence = 0.75  # 读图模式：基础0.75
            else:
                base_confidence = 0.90  # JSON模式：基础0.90
            
            # 获取清晰度分数
            frames = video_state.get('frames', [])
            clarity_adjustment = 0.0
            
            if frames:
                # 如果指定了时间，找到最接近的帧
                if target_time is not None:
                    closest_frame = min(frames, key=lambda f: abs(f.get('time', 0) - target_time))
                    clarity = closest_frame.get('clarity_score')
                else:
                    # 使用所有帧的平均清晰度
                    clarities = [f.get('clarity_score') for f in frames if f.get('clarity_score') is not None]
                    clarity = sum(clarities) / len(clarities) if clarities else None
                
                # 根据清晰度调整 (clarity通常0.0-1.0，映射到±0.05)
                if clarity is not None:
                    # 将clarity (0-1) 映射到 (-0.05 到 +0.05)
                    clarity_adjustment = (clarity - 0.5) * 0.1  # clarity=0.5时adjustment=0, clarity=1.0时adjustment=0.05
            
            # 添加小的随机波动 (±0.05)，让同一帧的多次回答略有不同
            random_variation = random.uniform(-0.05, 0.05)
            
            # 计算最终confidence
            final_confidence = base_confidence + clarity_adjustment + random_variation
            
            # 确保在合理范围内
            if use_vision:
                # 读图模式: 0.70-0.85
                final_confidence = max(0.70, min(0.85, final_confidence))
            else:
                # JSON模式: 0.85-0.95
                final_confidence = max(0.85, min(0.95, final_confidence))
            
            return round(final_confidence, 2)
        except Exception as e:
            print(f"[Warning] Failed to calculate confidence: {e}")
            # 默认值
            return 0.75 if use_vision else 0.90
    
    def _is_location_question(self, question: str) -> bool:
        """
        检测是否是位置/定位类型的问题
        包括：highlight, where is, locate, find, point out等
        
        这类问题应该返回简短的位置描述，而不是详细分析
        
        Args:
            question: 用户问题
        
        Returns:
            True如果是位置问题，False否则
        """
        question_lower = question.lower()
        
        # 位置相关关键词
        location_keywords = [
            'highlight', 'point out', 'locate', 'find',
            'where is', 'where are', 'where\'s',
            'position of', 'location of'
        ]
        
        return any(keyword in question_lower for keyword in location_keywords)
    
    def _is_step_question(self, question: str) -> bool:
        """
        检测是否是询问当前手术步骤的问题
        
        Args:
            question: 用户问题
        
        Returns:
            True如果是步骤问题，False否则
        """
        question_lower = question.lower()
        
        # 步骤相关关键词（中英文）
        step_keywords = [
            'step', 'stage', 'phase', 'procedure',
            '步骤', '阶段', '阶段', '流程',
            'what step', 'which step', 'current step',
            '什么步骤', '当前步骤', '现在步骤'
        ]
        
        return any(keyword in question_lower for keyword in step_keywords)
    
    def answer_question(self, question: str, video_state: Dict,
                       frame_image_paths: List[Path] = None, target_time: Optional[float] = None,
                       use_vision: bool = False) -> Dict:
        """
        回答关于视频的问题（可选择使用视觉分析模式）
        
        Args:
            question: 用户问题
            video_state: 优化的视频状态（压缩格式）
            frame_image_paths: 帧图像路径列表（use_vision=True时使用）
            target_time: 可选的目标时间戳（None 表示整个视频）
            use_vision: 是否启用视觉分析模式（True=发送图像到GPT-5，False=仅JSON数据用gpt-4o-mini）
        
        Returns:
            答案字典
        """
        print(f"\n[Q] Processing question (original): {question}")
        
        # ⚡ 智能血管名称标准化（支持多种说法，提高语音识别容错率）
        normalized_question = self._normalize_vessel_names(question)
        question = normalized_question  # 使用标准化后的问题
        
        print(f"[Q] Processing question (normalized): {question}")
        
        # 检测是否是步骤问题（如果是，强制使用vision模式）
        is_step_query = self._is_step_question(question)
        if is_step_query:
            print(f"   [STEP] Step identification question detected - forcing vision mode")
            use_vision = True  # 强制使用vision模式
            # 确保有图像路径
            if not frame_image_paths or len(frame_image_paths) == 0:
                print(f"   [WARNING] Step question requires image, but no image provided")
        
        # 检测是否是位置问题（包括highlight, where is等）
        is_location_query = self._is_location_question(question)
        
        if target_time:
            print(f"   Target time: {target_time:.1f}s")
        
        # 根据use_vision选择模型和提示词
        if use_vision:
            model_to_use = LLMConfig.VISION_MODEL_NAME
            # 如果是步骤问题，使用步骤识别prompt
            if is_step_query:
                system_prompt = STEP_IDENTIFICATION_PROMPT
                print(f"   Mode: Step identification (sending image to {model_to_use})")
            else:
                system_prompt = self._get_vision_system_prompt()
                print(f"   Mode: Visual analysis (sending image to {model_to_use})")
            max_tokens = LLMConfig.VISION_MAX_TOKENS
        else:
            model_to_use = self.model
            system_prompt = SYSTEM_PROMPT
            max_tokens = LLMConfig.MAX_TOKENS
            print(f"   Mode: JSON data only (no images, using {model_to_use})")
        
        # 检测是否询问第一次出现的时间
        first_appearance_info = self._detect_first_appearance_query(question, video_state)
        
        # 准备优化的上下文
        context_message = self._prepare_optimized_context(
            video_state, 
            target_time, 
            context_window_seconds=LLMConfig.TEMPORAL_CONTEXT_SECONDS
        )
        
        # 如果检测到第一次出现的询问，在上下文中添加答案信息
        if first_appearance_info:
            context_message += f"\n\n## First Appearance Information\n"
            context_message += f"**IMPORTANT**: User is asking about when {first_appearance_info['vessel']} first appears.\n"
            context_message += f"**Answer**: {first_appearance_info['description']}\n"
            context_message += f"Use this information to answer the user's question directly.\n"
        
        # 构建消息内容
        frame_width = video_state.get('frame_width', 1920)
        frame_height = video_state.get('frame_height', 1080)
        
        if use_vision:
            # 视觉分析模式：发送图像和简化的问题
            user_content = []
            
            # 添加图像（如果提供）
            if frame_image_paths and len(frame_image_paths) > 0:
                # 使用第一帧进行分析
                first_frame = frame_image_paths[0]
                if first_frame.exists():
                    try:
                        base64_image = self._encode_image_to_base64(first_frame)
                        user_content.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}",
                                "detail": "high"
                            }
                        })
                        print(f"   Image encoded: {first_frame.name}")
                    except Exception as e:
                        print(f"   [WARNING] Failed to encode image: {e}")
            
            # 如果是步骤问题，使用简化的prompt
            if is_step_query:
                question_text = f"""## User Question
{question}

## Instructions
Identify the current surgical step from the image. Respond with ONLY the step name from the available steps list.
"""
            else:
                # 统一使用标准prompt（针对location/highlight问题优化）
                question_text = f"""## User Question
{question}

## Instructions
Analyze the surgical image and answer the question as a senior LAP cholecystectomy surgical assistant.

**IMPORTANT - Response Scope**:
1. **IF the question asks to LOCATE/HIGHLIGHT a structure** (e.g., "highlight gallbladder", "where is cystic duct", "locate Calot's triangle"):
   → Directly state the location in ONE sentence
   → Format: "[Structure] visualized [location description]."
   → Focus on relationship to gallbladder, liver, and Calot's triangle if applicable
   → Examples:
     • "Gallbladder visualized in the upper field, around 11 o'clock."
     • "Cystic duct visible at 2 o'clock position, connecting to gallbladder."
     • "Calot's triangle visible, well exposed between gallbladder and liver."
   → DO NOT say "unable to highlight" or "cannot highlight" - just describe the location
   
2. **IF the question asks about VISIBILITY** (e.g., "is gallbladder visible", "can you see cystic duct"):
   → Answer with Yes/No and brief location if visible
   
3. **IF the question is GENERAL** (e.g., "describe what's happening", "describe the scene"):
   → Provide comprehensive overview covering:
   - Key anatomical structures visible (Gallbladder, Cystic Duct, Calot's Triangle, Liver, Hepatic Vein)
   - Surgical instruments and their actions
   - Visual clarity and exposure"""
            
            # 添加格式说明
            question_text += """

**Response Format**:
- CONCISE: 30-50 words max (for general) or 20-30 words (for specific/location queries)
- ACCURATE: Use correct anatomical terminology
- PROFESSIONAL: Like a surgical assistant speaking to the surgeon

Examples:
- Location Q: "Where is the gallbladder?" or "Highlight gallbladder" → A: "Gallbladder visible at 11 o'clock position, clearly exposed."
- General Q: "Describe what's happening" → A: "Gallbladder at 11 o'clock, cystic duct at 2 o'clock, grasper retracting gallbladder. Calot's triangle well exposed. Clear visualization, safe dissection."
"""
            
            user_content.append({
                "type": "text",
                "text": question_text
            })
        else:
            # JSON数据模式：仅文本（原有逻辑）
            user_content = [
                {
                    "type": "text",
                    "text": f"""{context_message}

## Context
This is a LAP (laparoscopic) cholecystectomy video focusing on gallbladder removal and Calot's triangle dissection. All questions are related to this surgical procedure.

## User Question
{question}

## Instructions
Answer the question BRIEFLY (1-2 sentences, under 30 words). Use the JSON data above if available. If the answer is not in the data, provide general surgical guidance relevant to this cholecystectomy procedure.

Rules:
- Direct answer first, one detail if needed
- Use simple spoken language
- If data unavailable in JSON: Provide brief general surgical guidance for cholecystectomy procedures
- No explanations unless critical
- Maximum 30 words
- Focus on Gallbladder, Cystic Duct, Calot's Triangle, Liver, Hepatic Vein, and Instruments identification and safety

**Available JSON Fields** (check these in the frame data):
- `tissues`: Dict containing tissue classes relevant to cholecystectomy:
  * `gallbladder` - Gallbladder visibility and position
  * `cystic_duct` - Cystic duct visibility and position
  * `liver` - Liver visibility and position
  * `hepatic_vein` - Hepatic vein visibility and position
  * `grasper` - Surgical instruments (graspers)
  * `l_hook_electrocautery` - Electrocautery instrument
  * `connective_tissue` - Connective tissue around Calot's triangle
  * `blood` - Blood or bleeding
  * `fat` - Fatty tissue
- `instrument_visible`, `instrument_count`, `instruments` - Surgical instruments information
  * `instrument_count`: Number of individual instruments (e.g., 2 means two separate instruments)
  * `instruments`: Array of individual instrument instances, each with:
    - `bbox`: [x, y, width, height] - bounding box
    - `centroid`: [cx, cy] - center point of the bbox
- `clarity_score` - Frame clarity (0.0-1.0)
- `phase` - Current surgical phase (e.g., "preparation", "calot_triangle_dissection")

**For instrument count questions** (e.g., "how many instruments"):
- Check `instrument_count` field directly, or count `grasper` and `l_hook_electrocautery` in `tissues`
- Answer format: "There are [N] instruments visible." or "[N] instruments are visible."

**For visibility questions (Is [structure] visible?):**
- FIRST answer: "Yes, [structure] is visible" or "No, [structure] is not visible"
- IF visible, THEN add location using natural language
- Example: "Yes, gallbladder is visible around 11 o'clock."

**For first appearance questions (When does [structure] first appear?):**
- If "First Appearance Information" is provided in context above, USE THAT EXACT INFORMATION
- Format: "[Structure] first appears at [X] seconds" or "[Structure] is visible from the start"
- Example: "Cystic duct first appears at 2.5 seconds."

**For position questions (Where is [structure/instrument]?):**
- USE the natural language position descriptions provided in context
- Position descriptions use clock positions and relative spatial terms
- **For instruments**: Check `instrument_visible` field or `tissues.grasper` / `tissues.l_hook_electrocautery`. If true, use `instruments` array or tissue bbox. Each instrument has `bbox` and `centroid` fields. Use these to describe location.
- **Natural language examples** (suitable for voice):
  * "in the upper area, around 11 o'clock"
  * "slightly to the right"
  * "in the center"
  * "slightly toward the top"
  * "in the lower-right area, around 5 o'clock"
  * "Instrument visible in the upper area, around 1 o'clock"
- **NEVER** use percentages like "25% from left"
- **NEVER** output raw coordinates like [x, y, w, h] or pixel values
- Speak naturally, like a surgical assistant talking to the surgeon
"""
                }
            ]
        
        # 构建消息
        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_content
            }
        ]
        
        # 调用 API
        # GPT-5 需要使用 max_completion_tokens 而不是 max_tokens，且不支持自定义 temperature
        api_params = {
            "model": model_to_use,
            "messages": messages
        }
        
        # 检查是否是 GPT-5 或类似的模型
        is_gpt5_like = "gpt-5" in model_to_use.lower() or "o1" in model_to_use.lower()
        
        if is_gpt5_like:
            api_params["max_completion_tokens"] = max_tokens
            # GPT-5 不支持自定义 temperature，使用默认值（不传递该参数）
        else:
            api_params["max_tokens"] = max_tokens
            api_params["temperature"] = LLMConfig.TEMPERATURE
        
        try:
            response = self.client.chat.completions.create(**api_params)
            
            answer_text = response.choices[0].message.content
            
            # 计算confidence（在获取答案后）
            confidence = self._calculate_confidence(
                video_state, 
                target_time, 
                use_vision=use_vision
            )
            
            # 在答案末尾添加confidence值
            answer_with_confidence = f"{answer_text.strip()} Confidence {confidence:.2f}."
            
            # 计算 token 使用
            usage = response.usage
            
            result = {
                "question": question,
                "answer": answer_with_confidence,
                "confidence": confidence,
                "context": {
                    "target_time": target_time,
                    "video_id": video_state['video_id'],
                    "sampled_frames": video_state['sampled_frames'],
                    "total_frames": video_state['total_frames'],
                    "data_source": "Visual analysis (image sent)" if use_vision else "JSON only (no images)"
                },
                "token_usage": {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens
                },
                "model_used": model_to_use,
                "disclaimer": None  # Disabled for concise speech-to-speech responses
            }
            
            mode_desc = "visual analysis" if use_vision else "concise mode for speech-to-speech"
            print(f"[OK] Answer generated ({mode_desc})")
            print(f"   Model: {model_to_use}")
            print(f"   Token usage: {usage.total_tokens} (prompt: {usage.prompt_tokens}, completion: {usage.completion_tokens})")
            
            return result
            
        except Exception as e:
            print(f"[ERROR] API call error: {e}")
            return {
                "error": str(e),
                "question": question
            }
    
    def interpret_video(self, video_state: Dict, frame_image_path: Path) -> Dict:
        """
        生成视频的综合解释（使用优化的上下文）
        
        Args:
            video_state: 优化的视频状态
            frame_image_path: 代表帧图像路径
        
        Returns:
            解释结果字典
        """
        print(f"\n[AI] Generating LLM interpretation...")
        
        # 准备优化的上下文（整体概览）
        context_message = self._prepare_optimized_context(video_state, target_time=None)
        
        # 编码图像
        image_base64 = self._encode_image(frame_image_path)
        
        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"""{context_message}

## Task
Analyze the provided surgical video data and representative frame. Generate a structured interpretation including:
1. **Overall Summary**: Describe the overall surgical procedure
2. **Key Findings**: List significant observations from the statistics and events
3. **Temporal Pattern**: Describe how visibility and instrument activity changed over time

Be concise, factual, and grounded in the provided data."""
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    }
                ]
            }
        ]
        
        # 调用 API
        # GPT-5 需要使用 max_completion_tokens 而不是 max_tokens，且不支持自定义 temperature
        api_params = {
            "model": self.model,
            "messages": messages
        }
        
        # 检查是否是 GPT-5 或类似的模型
        is_gpt5_like = "gpt-5" in self.model.lower() or "o1" in self.model.lower()
        
        if is_gpt5_like:
            api_params["max_completion_tokens"] = LLMConfig.MAX_TOKENS
            # GPT-5 不支持自定义 temperature，使用默认值（不传递该参数）
        else:
            api_params["max_tokens"] = LLMConfig.MAX_TOKENS
            api_params["temperature"] = LLMConfig.TEMPERATURE
        
        try:
            response = self.client.chat.completions.create(**api_params)
            
            interpretation_text = response.choices[0].message.content
            usage = response.usage
            
            result = {
                "video_id": video_state['video_id'],
                "interpretation": interpretation_text,
                "global_stats": video_state.get('global_stats', {}),
                "events_count": len(video_state.get('events', [])),
                "token_usage": {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens
                },
                "optimization": {
                    "sampled_frames": video_state['sampled_frames'],
                    "total_frames": video_state['total_frames'],
                    "compression_ratio": f"{100*(1 - video_state['sampled_frames']/video_state['total_frames']):.1f}%"
                },
                "model_used": self.model,
                "disclaimer": MEDICAL_DISCLAIMER if LLMConfig.ENABLE_MEDICAL_DISCLAIMER else None
            }
            
            print(f"[OK] Interpretation generated")
            print(f"   Token usage: {usage.total_tokens}")
            
            return result
            
        except Exception as e:
            print(f"[ERROR] API call error: {e}")
            return {
                "error": str(e),
                "video_id": video_state['video_id']
            }

