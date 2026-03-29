"""
Optimized Video State Exporter with Token-Efficient History
智能采样和事件检测，减少 LLM token 消耗
"""
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
from tqdm import tqdm


class NumpyEncoder(json.JSONEncoder):
    """自定义 JSON encoder 处理 numpy 类型"""
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int_, np.intc, np.intp, np.int8,
                           np.int16, np.int32, np.int64, np.uint8, np.uint16,
                           np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float_, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.bool_, np.bool)):
            return bool(obj)
        elif isinstance(obj, bool):
            return bool(obj)  # Python bool 也应该明确处理
        return super().default(obj)


class OptimizedVideoStateExporter:
    """
    优化的视频状态导出器
    - 智能采样（而非每帧记录）
    - 事件检测（记录状态变化）
    - 统计摘要（时间段汇总）
    """
    
    def __init__(self, video_name: str, 
                 sampling_interval: float = 2.0,  # 每 2 秒采样一次
                 event_detection: bool = True):
        """
        初始化导出器
        
        Args:
            video_name: 视频名称
            sampling_interval: 采样间隔（秒）
            event_detection: 是否启用事件检测
        """
        self.video_name = video_name
        self.sampling_interval = sampling_interval
        self.event_detection = event_detection
        
    def _compute_clarity_score(self, frame: np.ndarray) -> float:
        """
        Calculate frame clarity using Laplacian variance
        
        Normalized to [0, 1] range:
        - 0.0-0.3: Poor clarity (blurry, low detail)
        - 0.3-0.5: Moderate clarity
        - 0.5-0.7: Good clarity
        - 0.7-1.0: Excellent clarity (sharp, high detail)
        
        Normalizer calibrated for surgical video frames (typically 400-600 variance)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        clarity = min(laplacian_var / 1000.0, 1.0)  # Changed from 200 to 1000 for better discrimination
        return clarity
    
    def _find_video_file(self, segmentation_path: Path, video_frames_dir: Path) -> Optional[Path]:
        """
        ⚡ 自动查找原始视频文件（用于快速读取帧）
        
        搜索策略：
        1. segmentation/demo_outputs/video_name.mp4
        2. segmentation/videos/video_name.mp4
        3. video_frames_dir/../video_name.mp4
        4. 项目根目录/videos/video_name.mp4
        """
        # 从video_name推断可能的视频文件名
        video_patterns = [
            self.video_name + '.mp4',
            self.video_name.replace('_demo', '') + '.mp4',
            self.video_name + '.avi',
        ]
        
        # 搜索路径
        base_dir = segmentation_path.parent.parent.parent  # 从 segmentation/demo_outputs/xxx 回到项目根
        search_dirs = [
            segmentation_path.parent.parent,  # segmentation/demo_outputs/
            base_dir / 'segmentation' / 'videos',
            base_dir / 'videos',
            video_frames_dir.parent if video_frames_dir else None,
        ]
        
        for search_dir in search_dirs:
            if not search_dir or not search_dir.exists():
                continue
            
            for pattern in video_patterns:
                video_file = search_dir / pattern
                if video_file.exists():
                    return video_file
        
        return None
    
    def _precompute_clarity_from_video(self, video_file: Path, sampled_frames: list, fps: float) -> Dict[int, float]:
        """
        ⚡ 从视频文件预计算所有clarity scores（快速方法）
        """
        clarity_scores = {}
        cap = cv2.VideoCapture(str(video_file))
        
        if not cap.isOpened():
            print(f"   ⚠️  无法打开视频文件，回退到图片模式")
            cap.release()
            return {}
        
        for frame_idx in tqdm(sampled_frames, desc="⚡ Computing clarity"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret and frame is not None:
                clarity_scores[frame_idx] = self._compute_clarity_score(frame)
            else:
                clarity_scores[frame_idx] = 0.75  # 默认值
        
        cap.release()
        return clarity_scores
    
    def _extract_bbox(self, mask: np.ndarray) -> Optional[List[int]]:
        """从掩码提取边界框"""
        if mask.sum() == 0:
            return None
        
        coords = np.column_stack(np.where(mask > 0))
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        
        return [int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)]
    
    def _extract_geometry_features(self, mask: np.ndarray) -> Optional[Dict]:
        """
        从掩码提取几何特征（用于牵拉检测）
        
        Args:
            mask: 二值掩码（0/1 或 0/255）
        
        Returns:
            Dict 包含:
                - centroid: [cx, cy] 重心坐标
                - orientation_deg: 主轴方向角度（0-180度）
                - major_axis_length: 主轴长度（像素）
                - minor_axis_length: 次轴长度（像素）
                - elongation_ratio: 拉伸比（主轴/次轴）
                - area_px: 像素面积
        """
        if mask.sum() < 100:  # 至少100像素才计算
            return None
        
        mask_uint8 = mask.astype(np.uint8)
        
        # 1. 计算重心
        M = cv2.moments(mask_uint8)
        if M["m00"] == 0:
            return None
        
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        area_px = M["m00"]
        
        # 2. 计算主轴/次轴（使用最小外接旋转矩形）
        coords = np.column_stack(np.where(mask > 0))
        # coords 是 (row, col) 格式，需要转成 (x, y) 格式
        points = np.array([[col, row] for row, col in coords], dtype=np.float32)
        
        try:
            # minAreaRect 返回 ((center_x, center_y), (width, height), angle)
            rect = cv2.minAreaRect(points)
            (rect_cx, rect_cy), (rect_w, rect_h), angle = rect
            
            # 主轴是长边，次轴是短边
            if rect_w >= rect_h:
                major_axis_length = rect_w
                minor_axis_length = rect_h
                orientation_deg = angle
            else:
                major_axis_length = rect_h
                minor_axis_length = rect_w
                orientation_deg = angle + 90
            
            # 将角度归一化到 0-180 范围
            orientation_deg = orientation_deg % 180
            
            # 计算拉伸比
            elongation_ratio = major_axis_length / minor_axis_length if minor_axis_length > 0 else 1.0
            
            return {
                'centroid': [float(cx), float(cy)],
                'orientation_deg': float(orientation_deg),
                'major_axis_length_px': float(major_axis_length),
                'minor_axis_length_px': float(minor_axis_length),
                'elongation_ratio': float(elongation_ratio),
                'area_px': float(area_px),
            }
        except Exception as e:
            # 如果计算失败（极端情况），返回基础信息
            return {
                'centroid': [float(cx), float(cy)],
                'orientation_deg': 0.0,
                'major_axis_length_px': 0.0,
                'minor_axis_length_px': 0.0,
                'elongation_ratio': 1.0,
                'area_px': float(area_px),
            }

    def _compute_perimeter(self, mask: np.ndarray) -> float:
        """
        计算掩码边界的近似周长，用于衡量局部形变程度。
        为了控制开销，只在关键牵拉组织上调用。
        """
        if mask.sum() < 50:
            return 0.0
        mask_uint8 = (mask > 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = 0.0
        for cnt in contours:
            if cv2.contourArea(cnt) < 30:
                continue
            perimeter += cv2.arcLength(cnt, closed=True)
        return float(perimeter)
    
    def _apply_temporal_smoothing(self, frames_data: List[Dict], alpha: float = 0.3) -> None:
        """
        对几何特征进行时序平滑（指数移动平均），减少抖动影响
        
        Args:
            frames_data: 帧数据列表（会被原地修改）
            alpha: 平滑系数（0-1），越小越平滑，建议 0.2-0.4
        """
        structures = ['ima', 'imv', 'ureter']
        
        for struct in structures:
            # 初始化平滑值为第一个可见帧的值
            smooth_centroid = None
            smooth_orientation = None
            smooth_major_length = None
            
            for frame_data in frames_data:
                geom = frame_data.get(f'{struct}_geometry')
                if not geom:
                    continue
                
                # 第一帧：直接使用原始值
                if smooth_centroid is None:
                    smooth_centroid = geom['centroid'][:]
                    smooth_orientation = geom['orientation_deg']
                    smooth_major_length = geom['major_axis_length_px']
                else:
                    # 指数移动平均：smooth = alpha * current + (1-alpha) * smooth_prev
                    smooth_centroid[0] = alpha * geom['centroid'][0] + (1-alpha) * smooth_centroid[0]
                    smooth_centroid[1] = alpha * geom['centroid'][1] + (1-alpha) * smooth_centroid[1]
                    smooth_orientation = alpha * geom['orientation_deg'] + (1-alpha) * smooth_orientation
                    smooth_major_length = alpha * geom['major_axis_length_px'] + (1-alpha) * smooth_major_length
                
                # 保存平滑后的值
                geom['centroid_smooth'] = [float(smooth_centroid[0]), float(smooth_centroid[1])]
                geom['orientation_deg_smooth'] = float(smooth_orientation)
                geom['major_axis_length_px_smooth'] = float(smooth_major_length)
    
    def _compute_dynamics(self, frames_data: List[Dict]) -> None:
        """
        计算相邻帧之间的变化量（dynamics），用于牵拉检测
        
        Args:
            frames_data: 帧数据列表（会被原地修改，添加 dynamics 字段）
        """
        structures = ['ima', 'imv', 'ureter']
        
        for i in range(1, len(frames_data)):
            curr_frame = frames_data[i]
            prev_frame = frames_data[i-1]
            
            dynamics = {}
            
            for struct in structures:
                curr_geom = curr_frame.get(f'{struct}_geometry')
                prev_geom = prev_frame.get(f'{struct}_geometry')
                
                if not curr_geom or not prev_geom:
                    continue
                
                # 使用平滑后的值计算变化，更稳健
                curr_centroid = curr_geom.get('centroid_smooth', curr_geom['centroid'])
                prev_centroid = prev_geom.get('centroid_smooth', prev_geom['centroid'])
                curr_orientation = curr_geom.get('orientation_deg_smooth', curr_geom['orientation_deg'])
                prev_orientation = prev_geom.get('orientation_deg_smooth', prev_geom['orientation_deg'])
                curr_major = curr_geom.get('major_axis_length_px_smooth', curr_geom['major_axis_length_px'])
                prev_major = prev_geom.get('major_axis_length_px_smooth', prev_geom['major_axis_length_px'])
                
                # 1. 位置变化（重心位移）
                delta_x = curr_centroid[0] - prev_centroid[0]
                delta_y = curr_centroid[1] - prev_centroid[1]
                delta_centroid_px = np.sqrt(delta_x**2 + delta_y**2)
                
                # 位移方向单位向量
                motion_dir_unit = [0.0, 0.0]
                if delta_centroid_px > 0:
                    motion_dir_unit = [delta_x / delta_centroid_px, delta_y / delta_centroid_px]
                
                # 2. 方向变化（主轴角度变化）
                delta_orientation_deg = abs(curr_orientation - prev_orientation)
                # 处理角度周期性（0-180度）
                if delta_orientation_deg > 90:
                    delta_orientation_deg = 180 - delta_orientation_deg
                
                # 3. 长度变化（拉伸程度）
                major_length_change_ratio = curr_major / prev_major if prev_major > 0 else 1.0
                
                # 4. 拉伸比变化
                curr_elongation = curr_geom.get('elongation_ratio', 1.0)
                prev_elongation = prev_geom.get('elongation_ratio', 1.0)
                elongation_change_ratio = curr_elongation / prev_elongation if prev_elongation > 0 else 1.0
                
                # 5. 牵拉强度评分（0-1）
                # 综合位移、角度变化、拉伸变化，归一化到 0-1
                # 这些阈值可以根据实际数据调整
                displacement_score = min(delta_centroid_px / 50.0, 1.0)  # 50像素为满分
                rotation_score = min(delta_orientation_deg / 30.0, 1.0)  # 30度为满分
                stretch_score = min(abs(major_length_change_ratio - 1.0) / 0.5, 1.0)  # 50%变化为满分
                
                # 加权平均（位移权重最大）
                traction_intensity_score = (
                    0.5 * displacement_score +
                    0.3 * rotation_score +
                    0.2 * stretch_score
                )
                
                dynamics[struct] = {
                    'delta_centroid_px': round(float(delta_centroid_px), 2),
                    'motion_dir_unit': [round(float(x), 3) for x in motion_dir_unit],
                    'delta_orientation_deg': round(float(delta_orientation_deg), 2),
                    'major_length_change_ratio': round(float(major_length_change_ratio), 3),
                    'elongation_change_ratio': round(float(elongation_change_ratio), 3),
                    'traction_intensity_score': round(float(traction_intensity_score), 3)
                }
            
            if dynamics:
                curr_frame['dynamics'] = dynamics
    
    def _mark_traction_in_frames(self, frames_data: List[Dict], traction_events: List[Dict]) -> None:
        """
        标记每个 frame 是否处于牵拉事件期间
        
        Args:
            frames_data: 帧数据列表（会被直接修改）
            traction_events: 牵拉事件列表
        """
        if not traction_events:
            # 如果没有牵拉事件，标记所有帧为 false
            for frame in frames_data:
                frame['has_traction'] = False
            return
        
        for frame in frames_data:
            frame_time = frame['t']
            
            # 检查该帧是否在任何牵拉事件的时间范围内
            has_traction = False
            for event in traction_events:
                if event['start_time'] <= frame_time <= event['end_time']:
                    has_traction = True
                    break
            
            # 添加简单的牵拉标记
            frame['has_traction'] = has_traction
    
    def _filter_isolated_tissue_detections(self, frames_data: List[Dict], 
                                           tissue_types: List[str], 
                                           min_continuous_frames: int = 2) -> None:
        """
        过滤孤立的短暂检测（时序一致性后处理）
        
        思路：如果某个组织只在孤立的 1 帧可见，前后帧都不可见，很可能是误判，过滤掉。
        
        Args:
            frames_data: 帧数据列表（会被原地修改）
            tissue_types: 要过滤的组织类型列表（如 ['gallbladder', 'l_hook_electrocautery', ...]）
            min_continuous_frames: 最小连续可见帧数（默认 2，即孤立 1 帧会被过滤）
        """
        if not frames_data or len(frames_data) < 3:
            return
        
        for tissue_type in tissue_types:
            # 扫描每一帧，检查该组织是否为"孤立检测"
            for i in range(len(frames_data)):
                frame = frames_data[i]
                tissue = frame.get('tissues', {}).get(tissue_type)
                
                if not tissue or not tissue.get('visible'):
                    continue  # 当前帧该组织不可见，跳过
                
                # 检查前后帧的可见性
                # 前一帧
                prev_visible = False
                if i > 0:
                    prev_tissue = frames_data[i-1].get('tissues', {}).get(tissue_type, {})
                    prev_visible = prev_tissue.get('visible', False)
                
                # 后一帧
                next_visible = False
                if i < len(frames_data) - 1:
                    next_tissue = frames_data[i+1].get('tissues', {}).get(tissue_type, {})
                    next_visible = next_tissue.get('visible', False)
                
                # 如果前后都不可见（孤立帧），标记为不可见
                if not prev_visible and not next_visible:
                    tissue['visible'] = False
                    tissue['pixel_count'] = 0
                    tissue['bbox'] = None
                    if 'geometry' in tissue:
                        tissue['geometry'] = None
        
        # 统计过滤效果
        filtered_counts = {}
        for tissue_type in tissue_types:
            still_visible = sum(1 for f in frames_data 
                              if f.get('tissues', {}).get(tissue_type, {}).get('visible', False))
            filtered_counts[tissue_type] = still_visible
        
        print(f"[Temporal Filter] Filtered isolated detections (min_continuous={min_continuous_frames} frames):")
        for tissue_type, count in filtered_counts.items():
            print(f"   - {tissue_type}: {count} frames still visible after filtering")
    
    def _detect_traction_events(self, frames_data: List[Dict], 
                                 min_duration_frames: int = 2,
                                 intensity_threshold: float = 0.3) -> List[Dict]:
        """
        检测牵拉事件（连续多帧的明显几何变化）
        
        Args:
            frames_data: 帧数据列表
            min_duration_frames: 最小持续帧数（至少几帧才算牵拉）
            intensity_threshold: 强度阈值（0-1），超过此值才考虑为牵拉
        
        Returns:
            牵拉事件列表
        """
        events = []
        structures = ['ima', 'imv', 'ureter', 'hypogastric']
        structure_names = {'ima': 'IMA', 'imv': 'IMV', 'ureter': 'Ureter', 'hypogastric': 'HypogastricNerves'}
        
        for struct in structures:
            # 收集该结构的所有有效 dynamics
            struct_dynamics = []
            for frame_data in frames_data:
                dynamics = frame_data.get('dynamics', {}).get(struct)
                if dynamics and dynamics['traction_intensity_score'] >= intensity_threshold:
                    struct_dynamics.append({
                        'frame_idx': frame_data['frame_idx'],
                        'time': frame_data['t'],
                        'intensity': dynamics['traction_intensity_score'],
                        'delta_centroid': dynamics['delta_centroid_px'],
                        'delta_orientation': dynamics['delta_orientation_deg'],
                        'length_change_ratio': dynamics['major_length_change_ratio'],
                        'motion_dir': dynamics['motion_dir_unit']
                    })
            
            if not struct_dynamics:
                continue
            
            # 检测连续片段
            current_event = None
            
            for i, dyn in enumerate(struct_dynamics):
                # 检查是否与前一个连续（时间间隔在采样间隔的1.5倍内）
                is_continuous = False
                if i > 0:
                    time_gap = dyn['time'] - struct_dynamics[i-1]['time']
                    if time_gap <= self.sampling_interval * 1.5:
                        is_continuous = True
                
                if current_event is None:
                    # 开始新事件
                    current_event = {
                        'start_idx': i,
                        'frames': [dyn]
                    }
                elif is_continuous:
                    # 继续当前事件
                    current_event['frames'].append(dyn)
                else:
                    # 当前事件结束，检查是否满足最小持续时间
                    if len(current_event['frames']) >= min_duration_frames:
                        events.append(self._create_traction_event(struct, structure_names[struct], current_event))
                    # 开始新事件
                    current_event = {
                        'start_idx': i,
                        'frames': [dyn]
                    }
            
            # 处理最后一个事件
            if current_event and len(current_event['frames']) >= min_duration_frames:
                events.append(self._create_traction_event(struct, structure_names[struct], current_event))
        
        # 按时间排序
        events.sort(key=lambda e: e['start_time'])
        return events
    
    def _create_traction_event(self, struct_id: str, struct_name: str, event_data: Dict) -> Dict:
        """
        从连续的牵拉帧创建事件记录
        
        Args:
            struct_id: 结构ID（ima/imv/ureter/hypogastric）
            struct_name: 结构显示名称
            event_data: 包含 frames 列表的字典
        
        Returns:
            牵拉事件字典
        """
        frames = event_data['frames']
        
        # 计算统计量
        start_time = frames[0]['time']
        end_time = frames[-1]['time']
        
        max_delta_centroid = max(f['delta_centroid'] for f in frames)
        max_delta_orientation = max(f['delta_orientation'] for f in frames)
        max_length_change_ratio = max(f['length_change_ratio'] for f in frames)
        avg_intensity = np.mean([f['intensity'] for f in frames])
        
        # 计算主要牵拉方向（平均运动方向）
        avg_motion_dir = np.mean([f['motion_dir'] for f in frames], axis=0)
        norm = np.linalg.norm(avg_motion_dir)
        if norm > 0:
            avg_motion_dir = avg_motion_dir / norm
        
        return {
            'type': 'traction',
            'structure': struct_name,
            'start_time': round(float(start_time), 1),
            'end_time': round(float(end_time), 1),
            'duration_s': round(float(end_time - start_time), 1),
            'max_delta_centroid_px': round(float(max_delta_centroid), 2),
            'max_delta_orientation_deg': round(float(max_delta_orientation), 2),
            'max_length_change_ratio': round(float(max_length_change_ratio), 3),
            'avg_traction_intensity': round(float(avg_intensity), 3),
            'direction_unit': [round(float(x), 3) for x in avg_motion_dir],
            'frame_count': len(frames)
        }
    
    def _detect_events(self, frames_data: List[Dict]) -> List[Dict]:
        """
        从帧数据中检测关键事件
        
        事件类型：
        - vessel_appear: 血管出现
        - vessel_disappear: 血管消失
        - clarity_change: 清晰度显著变化
        - traction: 牵拉事件（新增）
        """
        events = []
        
        for i in range(1, len(frames_data)):
            curr = frames_data[i]
            prev = frames_data[i-1]
            
            # 检测 IMA 状态变化
            if curr.get('ima_visible') and not prev.get('ima_visible'):
                events.append({
                    'type': 'vessel_appear',
                    'vessel': 'IMA',
                    'time': curr['t'],
                    'frame_idx': curr['frame_idx']
                })
            elif not curr.get('ima_visible') and prev.get('ima_visible'):
                events.append({
                    'type': 'vessel_disappear',
                    'vessel': 'IMA',
                    'time': curr['t'],
                    'frame_idx': curr['frame_idx']
                })
            
            # 检测 IMV 状态变化
            if curr.get('imv_visible') and not prev.get('imv_visible'):
                events.append({
                    'type': 'vessel_appear',
                    'vessel': 'IMV',
                    'time': curr['t'],
                    'frame_idx': curr['frame_idx']
                })
            elif not curr.get('imv_visible') and prev.get('imv_visible'):
                events.append({
                    'type': 'vessel_disappear',
                    'vessel': 'IMV',
                    'time': curr['t'],
                    'frame_idx': curr['frame_idx']
                })
            
            # 检测 Ureter 状态变化
            if curr.get('ureter_visible') and not prev.get('ureter_visible'):
                events.append({
                    'type': 'vessel_appear',
                    'vessel': 'Ureter',
                    'time': curr['t'],
                    'frame_idx': curr['frame_idx']
                })
            elif not curr.get('ureter_visible') and prev.get('ureter_visible'):
                events.append({
                    'type': 'vessel_disappear',
                    'vessel': 'Ureter',
                    'time': curr['t'],
                    'frame_idx': curr['frame_idx']
                })
            
            # 检测清晰度显著变化（>0.2）
            clarity_diff = abs(curr.get('clarity_score', 0) - prev.get('clarity_score', 0))
            if clarity_diff > 0.2:
                events.append({
                    'type': 'clarity_change',
                    'change': 'increase' if curr['clarity_score'] > prev['clarity_score'] else 'decrease',
                    'time': curr['t'],
                    'frame_idx': curr['frame_idx'],
                    'clarity': curr['clarity_score']
                })
        
        # 检测牵拉事件（基于 dynamics）
        traction_events = self._detect_traction_events(frames_data)
        events.extend(traction_events)
        
        return events
    
    def _detect_traction_from_lhook(self, frames_data: List[Dict],
                                    min_duration_frames: int = 1,
                                    intensity_threshold: float = 0.3) -> List[Dict]:
        """
        基于 Grasper 尖端在胆囊上的局部运动检测牵拉事件。
        使用接触区域周围的边界点位移来判断牵拉，更严谨地识别局部形变。
        
        改进：
        1. 需要至少前两帧都满足条件（不能只看前一帧）
        2. 排除镜头晃动（使用liver运动）
        3. 事件分割：当接触点位置明显跳变或Grasper运动方向明显转向时，结束当前事件并开启新事件
        """
        events: List[Dict] = []
        
        # 收集带有 Grasper 信息和 liver 信息的帧
        series: List[Dict] = []
        for f in frames_data:
            grasper = f.get('grasper_info') or {}
            if not grasper.get('visible'):
                continue
            
            # 获取liver的centroid用于排除镜头晃动
            liver_centroid = None
            liver_geom = f.get('tissues', {}).get('liver', {}).get('geometry')
            if liver_geom and liver_geom.get('centroid'):
                liver_centroid = liver_geom['centroid']
            
            series.append({
                't': f.get('t', 0.0),
                'frame_idx': f.get('frame_idx'),
                'tip': grasper.get('tip'),
                'dir_unit': grasper.get('dir_unit'),
                'contact': grasper.get('contact', False),
                'cp': grasper.get('contact_point'),
                'local_boundary_points': grasper.get('local_boundary_points'),  # 局部边界点
                'clarity': f.get('clarity_score', 1.0),
                'liver_centroid': liver_centroid,  # 用于排除镜头晃动
            })
        
        if len(series) < 3:  # 至少需要3帧才能检查前两帧
            return events
        
        active_frames: List[Dict] = []
        for i in range(2, len(series)):  # 从第3帧开始（索引2），可以检查前两帧
            prev2 = series[i - 2]  # 前两帧
            prev = series[i - 1]   # 前一帧
            curr = series[i]       # 当前帧
            
            # 必须至少前两帧和当前帧都在接触附近，且具有接触点和局部边界点
            if not (prev2.get('contact') or prev.get('contact') or curr.get('contact')):
                continue
            if prev2.get('tip') is None or prev.get('tip') is None or curr.get('tip') is None:
                continue
            if prev2.get('cp') is None or prev.get('cp') is None or curr.get('cp') is None:
                continue
            
            # 必须有局部边界点数据（现在只有两个点）
            prev2_boundary_pts = prev2.get('local_boundary_points')
            prev_boundary_pts = prev.get('local_boundary_points')
            curr_boundary_pts = curr.get('local_boundary_points')
            if prev2_boundary_pts is None or prev_boundary_pts is None or curr_boundary_pts is None:
                continue
            if len(prev2_boundary_pts) != 2 or len(prev_boundary_pts) != 2 or len(curr_boundary_pts) != 2:
                continue  # 必须正好是两个点
            
            # 检查前两帧（prev2->prev）和前一帧（prev->curr）是否都满足条件
            # 先检查 prev2->prev
            tip_prev2 = np.array(prev2['tip'], dtype=np.float32)
            tip_prev = np.array(prev['tip'], dtype=np.float32)
            v_hook_prev = tip_prev - tip_prev2
            v_hook_prev_norm = np.linalg.norm(v_hook_prev)
            
            # 再检查 prev->curr
            tip_curr = np.array(curr['tip'], dtype=np.float32)
            v_hook = tip_curr - tip_prev
            v_hook_norm = np.linalg.norm(v_hook)
            
            # 如果两段Grasper运动都太小，跳过
            if v_hook_prev_norm < 5.0 or v_hook_norm < 5.0:
                continue
            
            v_hook_unit = v_hook / v_hook_norm if v_hook_norm > 0 else np.array([0.0, 0.0])
            
            # 计算两个边界点的位移（prev->curr），并排除镜头晃动
            prev_pts_array = np.array(prev_boundary_pts, dtype=np.float32)  # shape: (2, 2)
            curr_pts_array = np.array(curr_boundary_pts, dtype=np.float32)  # shape: (2, 2)
            
            # 匹配对应的点（通过最近邻匹配，确保点的对应关系）
            # 对于两个点，简单匹配：计算所有可能的对应关系，选择总距离最小的
            pt0_prev = prev_pts_array[0]
            pt1_prev = prev_pts_array[1]
            pt0_curr = curr_pts_array[0]
            pt1_curr = curr_pts_array[1]
            
            # 两种匹配方式：0->0, 1->1 或 0->1, 1->0
            dist_match1 = np.linalg.norm(pt0_curr - pt0_prev) + np.linalg.norm(pt1_curr - pt1_prev)
            dist_match2 = np.linalg.norm(pt0_curr - pt1_prev) + np.linalg.norm(pt1_curr - pt0_prev)
            
            if dist_match1 <= dist_match2:
                matched_prev = prev_pts_array
                matched_curr = curr_pts_array
            else:
                matched_prev = prev_pts_array[[1, 0]]  # 交换顺序
                matched_curr = curr_pts_array
            
            # 计算两个点的位移向量
            displacements = matched_curr - matched_prev  # shape: (2, 2)
            displacement_norms = np.linalg.norm(displacements, axis=1)  # shape: (2,)
            
            # 排除镜头晃动：如果有liver信息，计算liver的运动
            if prev.get('liver_centroid') and curr.get('liver_centroid'):
                liver_prev = np.array(prev['liver_centroid'], dtype=np.float32)
                liver_curr = np.array(curr['liver_centroid'], dtype=np.float32)
                liver_displacement = liver_curr - liver_prev
                liver_disp_norm = np.linalg.norm(liver_displacement)
                
                # 如果liver运动较大，从边界点位移中减去liver运动（排除镜头晃动）
                if liver_disp_norm > 1.0:
                    displacements = displacements - liver_displacement  # 减去liver运动
                    displacement_norms = np.linalg.norm(displacements, axis=1)
            
            # 两个点都必须有显著位移（至少3像素）
            if displacement_norms[0] < 3.0 or displacement_norms[1] < 3.0:
                continue
            
            # 计算两个点的平均位移方向和大小
            avg_displacement_vector = np.mean(displacements, axis=0)  # 简单平均
            avg_disp_norm = np.linalg.norm(avg_displacement_vector)
            
            if avg_disp_norm < 1.0:
                continue
            
            avg_disp_unit = avg_displacement_vector / avg_disp_norm
            
            # 检查平均位移方向与 Grasper 运动方向的一致性
            alignment = float(np.dot(avg_disp_unit, v_hook_unit))
            
            if alignment <= 0.3:
                continue
            
            # 计算平均位移大小
            avg_displacement = float(np.mean(displacement_norms))
            
            # 计算牵拉强度（简化版：主要看位移大小和对齐度）
            disp_score = min(avg_displacement / 8.0, 1.0)
            alignment_score = (alignment + 1.0) / 2.0
            hook_motion_score = min(v_hook_norm / 10.0, 1.0)
            
            clarity = min(prev['clarity'], curr['clarity'])
            if clarity < 0.3:
                disp_score *= 0.5
            
            # 简化评分：位移权重0.6，对齐度权重0.3，Grasper运动权重0.1
            traction_intensity = 0.6 * disp_score + 0.3 * alignment_score + 0.1 * hook_motion_score
            
            if traction_intensity >= intensity_threshold:
                active_frames.append({
                    'frame_idx': curr['frame_idx'],
                    'time': curr['t'],
                    'intensity': float(traction_intensity),
                    'local_disp': avg_displacement,
                    'alignment': alignment,
                    'contact_point': curr.get('cp'),  # 保存接触点用于事件分割
                    'hook_dir': curr.get('dir_unit'),  # 保存Grasper方向用于事件分割
                })
        
        if not active_frames:
            return events
        
        # 按时间聚合为事件（只根据时间间隔分割，不根据接触点跳变或方向转向分割）
        current_event: Optional[Dict] = None
        for i, af in enumerate(active_frames):
            if current_event is None:
                current_event = {'frames': [af]}
                continue
            
            # 检查时间间隔（增大阈值，让连续的事件更容易合并）
            time_gap = af['time'] - active_frames[i - 1]['time']
            
            # 只根据时间间隔分割事件（如果时间间隔超过采样间隔的3倍，认为是新事件）
            if time_gap > self.sampling_interval * 3.0:
                if len(current_event['frames']) >= min_duration_frames:
                    events.append(self._create_lhook_traction_event(current_event))
                current_event = {'frames': [af]}
            else:
                current_event['frames'].append(af)
        
        if current_event and len(current_event['frames']) >= min_duration_frames:
            events.append(self._create_lhook_traction_event(current_event))
        
        events.sort(key=lambda e: e['start_time'])
        return events

    def _create_lhook_traction_event(self, event_data: Dict) -> Dict:
        """从 Grasper 局部牵拉帧创建事件记录，结构固定为 Gallbladder。"""
        frames = event_data['frames']
        start_time = frames[0]['time']
        end_time = frames[-1]['time']
        max_local_disp = max(f['local_disp'] for f in frames)
        avg_intensity = float(np.mean([f['intensity'] for f in frames]))
        avg_alignment = float(np.mean([f.get('alignment', 0.0) for f in frames]))
        
        return {
            'type': 'traction',
            'structure': 'Gallbladder',
            'by': 'Grasper',
            'start_time': round(float(start_time), 1),
            'end_time': round(float(end_time), 1),
            'duration_s': round(float(end_time - start_time), 1),
            'max_local_disp_px': round(float(max_local_disp), 2),
            'avg_traction_intensity': round(avg_intensity, 3),
            'avg_alignment': round(avg_alignment, 2),  # 局部边界点平均位移方向与Grasper方向的对齐度
            'frame_count': len(frames),
        }
    
    def _compute_segment_stats(self, frames_data: List[Dict], 
                               start_time: float, end_time: float) -> Dict:
        """
        计算时间段的统计摘要（13类组织）
        
        Args:
            frames_data: 帧数据列表
            start_time: 开始时间（秒）
            end_time: 结束时间（秒）
        
        Returns:
            统计摘要字典
        """
        segment_frames = [
            f for f in frames_data 
            if start_time <= f['t'] < end_time
        ]
        
        if not segment_frames:
            return {}
        
        # 计算13类组织的可见率
        tissue_stats = {}
        if segment_frames and 'tissues' in segment_frames[0]:
            # 获取所有组织类型
            all_tissues = segment_frames[0]['tissues'].keys()
            for tissue_key in all_tissues:
                visible_count = sum(1 for f in segment_frames 
                                  if f.get('tissues', {}).get(tissue_key, {}).get('visible', False))
                tissue_stats[f'{tissue_key}_visible_ratio'] = round(
                    visible_count / len(segment_frames), 2)
        
        # 计算平均清晰度
        avg_clarity = np.mean([f.get('clarity_score', 0) for f in segment_frames])
        
        return {
            'time_range': f"{start_time:.0f}s - {end_time:.0f}s",
            'frame_count': len(segment_frames),
            **tissue_stats,  # 13类组织的可见率
            'avg_clarity': round(avg_clarity, 2),
        }
    
    def export_from_combined(self, 
                            segmentation_predictions_path: Path,
                            tracking_results_path: Path,
                            video_frames_dir: Path,
                            fps: float = 15.0) -> Dict:
        """
        从分割和追踪结果导出优化的视频状态
        
        Args:
            segmentation_predictions_path: 分割预测文件路径
            tracking_results_path: 追踪结果路径
            video_frames_dir: 视频帧目录
            fps: 视频 FPS
        
        Returns:
            优化的视频状态字典
        """
        print(f"\nExporting optimized video state (smart sampling to save tokens)")
        print(f"   Sampling interval: {self.sampling_interval}s")
        print(f"   Event detection: {'enabled' if self.event_detection else 'disabled'}")
        
        # 1. 加载分割预测
        seg_data = np.load(segmentation_predictions_path, allow_pickle=True)
        vessel_predictions_raw = seg_data['predictions'].item()
        
        # 确保分割预测的键是整数（处理可能的字符串键）
        vessel_predictions = {}
        for key, value in vessel_predictions_raw.items():
            if isinstance(key, (int, np.integer)):
                vessel_predictions[int(key)] = value
            elif isinstance(key, str) and key.isdigit():
                vessel_predictions[int(key)] = value
            else:
                # 如果键不是数字，尝试转换或跳过
                try:
                    vessel_predictions[int(key)] = value
                except (ValueError, TypeError):
                    print(f"  Warning: Skipping non-numeric segmentation key: {key}")
        
        print(f"  Loaded {len(vessel_predictions)} segmentation predictions")
        
        # 2. 加载追踪结果
        track_data = np.load(tracking_results_path / "masks.npz", allow_pickle=True)
        
        # 兼容不同的 npz 格式
        if 'video_segments' in track_data:
            instrument_masks = track_data['video_segments'].item()
        elif 'masks' in track_data:
            instrument_masks = track_data['masks'].item()
        else:
            # 处理多种格式：frame_xxxxx 或字符串数字键
            print(f"  Detected frame-by-frame format, total {len(track_data.keys())} keys")
            sample_key = list(track_data.keys())[0] if track_data.keys() else None
            print(f"  Sample key format: '{sample_key}' (type: {type(sample_key).__name__})")
            
            instrument_masks = {}
            for key in track_data.keys():
                frame_num = None
                
                # 格式1: "frame_00000"
                if isinstance(key, str) and key.startswith('frame_'):
                    frame_num = int(key.split('_')[1])
                # 格式2: 字符串数字 "0", "1", "2"...
                elif isinstance(key, str) and key.isdigit():
                    frame_num = int(key)
                # 格式3: 整数键 0, 1, 2...
                elif isinstance(key, (int, np.integer)):
                    frame_num = int(key)
                
                if frame_num is not None:
                    # 注意：每个值可能是 0-D numpy array (dtype=object)，需要 .item() 提取字典
                    value = track_data[key]
                    if isinstance(value, np.ndarray) and value.dtype == object:
                        instrument_masks[frame_num] = value.item()
                    else:
                        instrument_masks[frame_num] = value
        
        # 3. 获取所有帧索引（取交集）
        seg_frames = set(vessel_predictions.keys())
        track_frames = set(instrument_masks.keys())
        common_frames = sorted(seg_frames & track_frames)
        
        # 调试信息：显示帧索引范围
        if seg_frames:
            print(f"  Segmentation frames: {min(seg_frames)} to {max(seg_frames)}, total {len(seg_frames)} frames")
        if track_frames:
            print(f"  Tracking frames: {min(track_frames)} to {max(track_frames)}, total {len(track_frames)} frames")
        print(f"  Common frames: {len(common_frames)} frames")
        
        if not common_frames:
            print("ERROR: No common frames between segmentation and tracking results")
            print(f"  Segmentation frame indices (sample): {sorted(list(seg_frames))[:10]}")
            print(f"  Tracking frame indices (sample): {sorted(list(track_frames))[:10]}")
            print("  This may indicate frame index mismatch. Trying to align frames...")
            
            # 尝试对齐：如果分割和追踪的帧数相同，可能是索引偏移问题
            if len(seg_frames) == len(track_frames):
                print("  Frame counts match, attempting index alignment...")
                seg_list = sorted(list(seg_frames))
                track_list = sorted(list(track_frames))
                # 尝试找到偏移量
                offset = track_list[0] - seg_list[0]
                if offset != 0:
                    print(f"  Detected offset: {offset}, trying to align...")
                    aligned_seg_frames = {idx + offset: vessel_predictions[idx] for idx in seg_frames}
                    common_frames = sorted(set(aligned_seg_frames.keys()) & track_frames)
                    if common_frames:
                        print(f"  Successfully aligned! Found {len(common_frames)} common frames")
                        vessel_predictions = aligned_seg_frames
                    else:
                        print("  Alignment failed, falling back to tracking-only export")
                        return None
                else:
                    return None
            else:
                return None
        
        total_duration = max(common_frames) / fps
        
        # 4. 智能采样：计算采样帧
        sampling_step = int(self.sampling_interval * fps)  # 例如 2秒 * 15fps = 30帧
        sampled_frames = common_frames[::sampling_step]  # 每隔 N 帧采样一次
        
        print(f"\nData statistics:")
        print(f"   Total frames: {len(common_frames)}")
        print(f"   Sampled frames: {len(sampled_frames)} (compression: {100*(1-len(sampled_frames)/len(common_frames)):.1f}%)")
        print(f"   Video duration: {total_duration:.1f}s")
        
        # 5. 处理采样帧（而非所有帧）
        frames_data = []
        
        # Get actual frame dimensions (from first frame)
        first_frame_path = video_frames_dir / f"{sampled_frames[0]:05d}.jpg"
        if first_frame_path.exists():
            first_frame = cv2.imread(str(first_frame_path))
            actual_height, actual_width = first_frame.shape[:2]
        else:
            # Fallback: assume standard resolution
            actual_height, actual_width = 1080, 1920
        
        # Get segmentation mask dimensions
        first_vessel_pred = vessel_predictions[sampled_frames[0]]
        seg_height, seg_width = first_vessel_pred.shape[:2]
        
        # Calculate scaling factors
        scale_x = actual_width / seg_width
        scale_y = actual_height / seg_height
        
        print(f"   Coordinate system alignment:")
        print(f"   - Segmentation resolution: {seg_width}x{seg_height}")
        print(f"   - Actual frame resolution: {actual_width}x{actual_height}")
        print(f"   - Scale factors: x={scale_x:.2f}, y={scale_y:.2f}")
        
        for frame_idx in tqdm(sampled_frames, desc="Processing sampled frames"):
            timestamp = frame_idx / fps
            
            # 获取血管预测
            vessel_pred = vessel_predictions[frame_idx]
            ima_mask = (vessel_pred == 1).astype(np.uint8)
            imv_mask = (vessel_pred == 2).astype(np.uint8)
            ureter_mask = (vessel_pred == 3).astype(np.uint8)
            
            # 血管信息（确保是 Python bool 类型，不是 numpy bool）
            ima_visible = bool(ima_mask.sum() > 100)  # 阈值：至少 100 像素
            imv_visible = bool(imv_mask.sum() > 100)
            ureter_visible = bool(ureter_mask.sum() > 100)
            ima_bbox_raw = self._extract_bbox(ima_mask) if ima_visible else None
            imv_bbox_raw = self._extract_bbox(imv_mask) if imv_visible else None
            ureter_bbox_raw = self._extract_bbox(ureter_mask) if ureter_visible else None
            
            # Scale bounding boxes to match tracking coordinate system
            ima_bbox = None
            imv_bbox = None
            ureter_bbox = None
            if ima_bbox_raw:
                ima_bbox = [
                    int(ima_bbox_raw[0] * scale_x),  # x
                    int(ima_bbox_raw[1] * scale_y),  # y
                    int(ima_bbox_raw[2] * scale_x),  # width
                    int(ima_bbox_raw[3] * scale_y)   # height
                ]
            if imv_bbox_raw:
                imv_bbox = [
                    int(imv_bbox_raw[0] * scale_x),
                    int(imv_bbox_raw[1] * scale_y),
                    int(imv_bbox_raw[2] * scale_x),
                    int(imv_bbox_raw[3] * scale_y)
                ]
            if ureter_bbox_raw:
                ureter_bbox = [
                    int(ureter_bbox_raw[0] * scale_x),
                    int(ureter_bbox_raw[1] * scale_y),
                    int(ureter_bbox_raw[2] * scale_x),
                    int(ureter_bbox_raw[3] * scale_y)
                ]
            
            # 获取器械掩码
            frame_instruments = instrument_masks.get(frame_idx, {})
            
            # 计算器械位置
            left_arm_tip = None
            right_arm_tip = None
            
            # 处理器械掩码（字典格式：{1: bool_array, 2: bool_array}）
            if isinstance(frame_instruments, dict):
                if 1 in frame_instruments:
                    mask1 = frame_instruments[1].squeeze()  # 去除多余维度 (1,H,W) -> (H,W)
                    if mask1.sum() > 0:  # 有像素
                        mask1_uint8 = mask1.astype(np.uint8)
                        M = cv2.moments(mask1_uint8)
                        if M["m00"] > 0:
                            left_arm_tip = [int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])]
                
                if 2 in frame_instruments:
                    mask2 = frame_instruments[2].squeeze()
                    if mask2.sum() > 0:
                        mask2_uint8 = mask2.astype(np.uint8)
                        M = cv2.moments(mask2_uint8)
                        if M["m00"] > 0:
                            right_arm_tip = [int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])]
            
            # 提取几何特征（用于牵拉检测）
            ima_geometry_raw = self._extract_geometry_features(ima_mask) if ima_visible else None
            imv_geometry_raw = self._extract_geometry_features(imv_mask) if imv_visible else None
            ureter_geometry_raw = self._extract_geometry_features(ureter_mask) if ureter_visible else None
            
            # 缩放几何特征到实际视频分辨率
            ima_geometry = None
            imv_geometry = None
            ureter_geometry = None
            
            if ima_geometry_raw:
                ima_geometry = {
                    'centroid': [ima_geometry_raw['centroid'][0] * scale_x, 
                                ima_geometry_raw['centroid'][1] * scale_y],
                    'orientation_deg': ima_geometry_raw['orientation_deg'],
                    'major_axis_length_px': ima_geometry_raw['major_axis_length_px'] * max(scale_x, scale_y),
                    'minor_axis_length_px': ima_geometry_raw['minor_axis_length_px'] * max(scale_x, scale_y),
                    'elongation_ratio': ima_geometry_raw['elongation_ratio'],
                    'area_px': ima_geometry_raw['area_px'] * scale_x * scale_y
                }
            
            if imv_geometry_raw:
                imv_geometry = {
                    'centroid': [imv_geometry_raw['centroid'][0] * scale_x, 
                                imv_geometry_raw['centroid'][1] * scale_y],
                    'orientation_deg': imv_geometry_raw['orientation_deg'],
                    'major_axis_length_px': imv_geometry_raw['major_axis_length_px'] * max(scale_x, scale_y),
                    'minor_axis_length_px': imv_geometry_raw['minor_axis_length_px'] * max(scale_x, scale_y),
                    'elongation_ratio': imv_geometry_raw['elongation_ratio'],
                    'area_px': imv_geometry_raw['area_px'] * scale_x * scale_y
                }
            
            if ureter_geometry_raw:
                ureter_geometry = {
                    'centroid': [ureter_geometry_raw['centroid'][0] * scale_x, 
                                ureter_geometry_raw['centroid'][1] * scale_y],
                    'orientation_deg': ureter_geometry_raw['orientation_deg'],
                    'major_axis_length_px': ureter_geometry_raw['major_axis_length_px'] * max(scale_x, scale_y),
                    'minor_axis_length_px': ureter_geometry_raw['minor_axis_length_px'] * max(scale_x, scale_y),
                    'elongation_ratio': ureter_geometry_raw['elongation_ratio'],
                    'area_px': ureter_geometry_raw['area_px'] * scale_x * scale_y
                }
            
            # 读取帧图像计算清晰度
            frame_path = video_frames_dir / f"{frame_idx:05d}.jpg"
            clarity = 0.5  # 默认值
            
            if frame_path.exists():
                frame = cv2.imread(str(frame_path))
                if frame is not None:
                    clarity = self._compute_clarity_score(frame)
            
            # 组装帧数据（压缩版，只保留关键信息）
            # 确保所有布尔值都是 Python 原生 bool 类型（不是 numpy bool）
            frame_data = {
                'frame_idx': int(frame_idx),
                't': round(float(timestamp), 1),  # 减少精度
                'ima_visible': bool(ima_visible) if ima_visible is not None else None,
                'imv_visible': bool(imv_visible) if imv_visible is not None else None,
                'ureter_visible': bool(ureter_visible) if ureter_visible is not None else None,
                'bleeding': False,  # Default: no bleeding detected (can be manually set to True)
                'ima_bbox': ima_bbox,
                'imv_bbox': imv_bbox,
                'ureter_bbox': ureter_bbox,
                'ima_geometry': ima_geometry,
                'imv_geometry': imv_geometry,
                'ureter_geometry': ureter_geometry,
                'left_arm_tip': left_arm_tip,
                'right_arm_tip': right_arm_tip,
                'clarity_score': round(float(clarity), 2),  # 2位精度足够
            }
            
            frames_data.append(frame_data)
        
        # 6. 时序平滑和变化量计算（用于牵拉检测）
        print("\nApplying temporal smoothing and computing dynamics...")
        self._apply_temporal_smoothing(frames_data, alpha=0.3)
        self._compute_dynamics(frames_data)
        print(f"   Completed dynamics computation for {len(frames_data)} frames")
        
        # 7. Event detection
        events = []
        if self.event_detection:
            print("\nDetecting key events (including traction)...")
            events = self._detect_events(frames_data)
            print(f"   Detected {len(events)} key events")
            
            # 统计牵拉事件
            traction_count = sum(1 for e in events if e['type'] == 'traction')
            if traction_count > 0:
                print(f"   - Traction events: {traction_count}")
            
            # 标记帧中的牵拉信息
            traction_events = [e for e in events if e.get('type') == 'traction']
            if traction_events:
                print(f"\nMarking frames with traction information...")
                self._mark_traction_in_frames(frames_data, traction_events)
                print(f"   Marked {sum(1 for f in frames_data if f.get('has_traction'))} frames with active traction")
        
        # 8. 时间段统计（每 30 秒一个摘要）
        segment_duration = 30  # 秒
        num_segments = int(np.ceil(total_duration / segment_duration))
        
        print(f"\nGenerating segment statistics (every {segment_duration}s)...")
        segment_stats = []
        
        for i in range(num_segments):
            start_time = i * segment_duration
            end_time = min((i + 1) * segment_duration, total_duration)
            
            stats = self._compute_segment_stats(frames_data, start_time, end_time)
            if stats:
                segment_stats.append(stats)
        
        # 9. 生成压缩的视频状态
        video_state = {
            'video_id': self.video_name,
            'fps': fps,
            'duration_s': round(total_duration, 1),
            'total_frames': len(common_frames),
            'sampled_frames': len(sampled_frames),
            'sampling_interval_s': self.sampling_interval,
            
            # Frame dimensions (for position description)
            'frame_width': int(actual_width),
            'frame_height': int(actual_height),
            
            # 核心数据：采样帧（而非全部帧）
            'frames': frames_data,  # 大幅减少的帧数
            
            # 事件列表（关键变化点）
            'events': events,
            
            # 时间段统计（摘要）
            'segment_stats': segment_stats,
            
            # 全局统计
            'global_stats': {
                'ima_visible_ratio': round(sum(1 for f in frames_data if f['ima_visible']) / len(frames_data), 2),
                'imv_visible_ratio': round(sum(1 for f in frames_data if f['imv_visible']) / len(frames_data), 2),
                'ureter_visible_ratio': round(sum(1 for f in frames_data if f.get('ureter_visible', False)) / len(frames_data), 2),
                'bleeding_ratio': round(sum(1 for f in frames_data if f.get('bleeding', False)) / len(frames_data), 2),
                'avg_clarity': round(np.mean([f['clarity_score'] for f in frames_data]), 2),
                'both_vessels_visible_ratio': round(sum(1 for f in frames_data if f['ima_visible'] and f['imv_visible']) / len(frames_data), 2),
            }
        }
        
        return video_state
    
    def export_from_segmentation_only(self,
                                     segmentation_predictions_path: Path,
                                     video_frames_dir: Path,
                                     fps: float = 15.0) -> Dict:
        """
        Export video state from segmentation data only (no tracking)
        Supports 13-class tissue segmentation
        
        ⚡ 自动优化：优先从视频文件读取帧（快10倍），找不到时回退到图片
        
        Args:
            segmentation_predictions_path: Path to segmentation predictions file (predictions.npz)
            video_frames_dir: Directory containing video frames
            fps: Original video FPS
        
        Returns:
            Video state dictionary with 13-class tissue information (instrument fields are None)
        """
        print(f"\nExporting video state from segmentation only (no tracking)")
        print(f"   Sampling interval: {self.sampling_interval}s")
        print(f"   Event detection: {'enabled' if self.event_detection else 'disabled'}")
        
        # ⚡ 自动查找视频文件以加速clarity计算
        video_file = self._find_video_file(segmentation_predictions_path, video_frames_dir)
        if video_file:
            print(f"   ⚡ 快速模式：从视频读取帧 (预期加速10-15倍)")
            print(f"   Video file: {video_file.name}")
        else:
            print(f"   常规模式：从图片文件读取帧")
        
        # 13类组织定义
        TISSUE_CLASSES = [
            'Black Background',      # 0
            'Abdominal Wall',        # 1
            'Liver',                 # 2
            'Gastrointestinal Tract', # 3
            'Fat',                   # 4
            'Grasper',               # 5
            'Connective Tissue',     # 6
            'Blood',                 # 7
            'Cystic Duct',           # 8
            'L-hook Electrocautery', # 9
            'Gallbladder',           # 10
            'Hepatic Vein',          # 11
            'Liver Ligament'         # 12
        ]
        
        # 1. Load segmentation predictions
        seg_data = np.load(segmentation_predictions_path, allow_pickle=True)
        vessel_predictions_raw = seg_data['predictions'].item()
        
        # Get original FPS from saved data (if available)
        if 'fps' in seg_data:
            fps = float(seg_data['fps'])
            print(f"   Using FPS from predictions file: {fps}")
        
        # Ensure segmentation prediction keys are integers
        vessel_predictions = {}
        for key, value in vessel_predictions_raw.items():
            if isinstance(key, (int, np.integer)):
                vessel_predictions[int(key)] = value
            elif isinstance(key, str) and key.isdigit():
                vessel_predictions[int(key)] = value
            else:
                try:
                    vessel_predictions[int(key)] = value
                except (ValueError, TypeError):
                    print(f"  Warning: Skipping non-numeric segmentation key: {key}")
        
        print(f"  Loaded {len(vessel_predictions)} segmentation predictions")
        
        if not vessel_predictions:
            print("ERROR: No segmentation predictions found")
            return None
        
        # 2. Get all frame indices (already sampled at 1 fps, so no need for additional sampling)
        seg_frames = sorted(vessel_predictions.keys())
        
        print(f"  Segmentation frames: {min(seg_frames)} to {max(seg_frames)}, total {len(seg_frames)} frames")
        
        total_duration = max(seg_frames) / fps if fps > 0 else 0
        
        # 3. Since we already have 1 frame per second, we can use all frames or apply additional sampling
        # For now, use all frames (they're already sampled at 1 fps)
        sampled_frames = seg_frames

        # 仅保留 13-class 胆囊路径：不再区分直肠/4-class，
        # 所有 segmentation 结果都按 13 类组织来解析。
        is_colorectal_global = False
        
        print(f"\nData statistics:")
        print(f"   Total frames: {len(seg_frames)}")
        print(f"   Sampled frames: {len(sampled_frames)}")
        print(f"   Video duration: {total_duration:.1f}s")
        print(f"   Tissue classes: {len(TISSUE_CLASSES)} classes")
        print(f"   Detected procedure type: cholecystectomy (13-class only)")
        
        # 4. Process frames
        frames_data = []
        
        # Get actual frame dimensions (from first frame if available)
        actual_height, actual_width = 1080, 1920  # Default
        seg_height, seg_width = None, None
        
        # Try to get dimensions from first prediction
        if sampled_frames:
            first_vessel_pred = vessel_predictions[sampled_frames[0]]
            seg_height, seg_width = first_vessel_pred.shape[:2]
            
            # Try to get actual frame dimensions from video_frames_dir
            # Look for frame files with different naming patterns
            frame_patterns = [
                f"{sampled_frames[0]:05d}.jpg",
                f"{sampled_frames[0]:06d}.jpg",
                f"frame_{sampled_frames[0]:05d}.jpg",
                f"frame_{sampled_frames[0]:06d}.jpg",
            ]
            
            for pattern in frame_patterns:
                frame_path = video_frames_dir / pattern
                if frame_path.exists():
                    first_frame = cv2.imread(str(frame_path))
                    if first_frame is not None:
                        actual_height, actual_width = first_frame.shape[:2]
                        break
        
        # Calculate scaling factors if we have segmentation dimensions
        scale_x = 1.0
        scale_y = 1.0
        if seg_height and seg_width:
            scale_x = actual_width / seg_width
            scale_y = actual_height / seg_height
            
            print(f"   Coordinate system alignment:")
            print(f"   - Segmentation resolution: {seg_width}x{seg_height}")
            print(f"   - Actual frame resolution: {actual_width}x{actual_height}")
            print(f"   - Scale factors: x={scale_x:.2f}, y={scale_y:.2f}")
        
        # ⚡ 预先计算所有clarity scores（快速模式或回退模式）
        clarity_cache = {}
        if video_file and video_file.exists():
            clarity_cache = self._precompute_clarity_from_video(video_file, sampled_frames, fps)
        
        for frame_idx in tqdm(sampled_frames, desc="Building JSON"):
            timestamp = frame_idx / fps if fps > 0 else 0.0
            
            # Get segmentation prediction（统一按 13-class 胆囊模型解析）
            seg_pred = vessel_predictions[frame_idx]
            
            # Cholecystectomy: Extract information for all 13 classes
            tissues = {}
            # 重点做几何和后续事件检测的目标组织
            traction_tissues = {
                10: 'gallbladder',      # Gallbladder
                8: 'cystic_duct',       # Cystic Duct
                11: 'hepatic_vein',     # Hepatic Vein
            }
            # 只做几何统计的组织
            geometry_only_tissues = {
                2: 'liver',
                12: 'liver_ligament',
            }
            # 需要额外记录位置的器械类别
            instrument_classes = {
                5: 'grasper',
                9: 'l_hook_electrocautery',
            }
            # 在 frame_data 中保存的器械信息占位（稍后填充）
            instrument_info = {}

            for class_idx, class_name in enumerate(TISSUE_CLASSES):
                if class_idx == 0:  # Skip background
                    continue
                
                # Create mask for this class
                class_mask = (seg_pred == class_idx).astype(np.uint8)
                
                # Check visibility（器械阈值稍低）
                min_pixels = 50 if class_idx in instrument_classes else 100
                visible = bool(class_mask.sum() > min_pixels)
                
                # Extract bounding box if visible
                bbox_raw = None
                bbox = None
                if visible:
                    bbox_raw = self._extract_bbox(class_mask)
                    if bbox_raw:
                        bbox = [
                            int(bbox_raw[0] * scale_x),
                            int(bbox_raw[1] * scale_y),
                            int(bbox_raw[2] * scale_x),
                            int(bbox_raw[3] * scale_y),
                        ]
                
                tissue_key = class_name.lower().replace(' ', '_').replace('-', '_')
                tissue_entry = {
                    'visible': visible,
                    'bbox': bbox,
                    'pixel_count': int(class_mask.sum()),
                }

                # ⚡ 对关键组织计算必要几何特征（phase检测需要）
                if visible and class_idx in {**traction_tissues, **geometry_only_tissues}:
                    M = cv2.moments(class_mask)
                    if M["m00"] > 0:
                        cx = M["m10"] / M["m00"]
                        cy = M["m01"] / M["m00"]
                        area = M["m00"]
                        
                        geom_dict = {
                            'centroid': [float(cx * scale_x), float(cy * scale_y)],
                            'area_px': float(area * scale_x * scale_y),
                        }
                        
                        # ⚡ 只为phase检测关键组织计算perimeter（gallbladder需要）
                        if class_idx == 10:  # Gallbladder - phase检测需要perimeter
                            perimeter = self._compute_perimeter(class_mask)
                            geom_dict['perimeter_px'] = perimeter * max(scale_x, scale_y)
                        
                        tissue_entry['geometry'] = geom_dict
                
                tissues[tissue_key] = tissue_entry

                # 器械的简化位置描述（bbox + centroid）
                if visible and class_idx in instrument_classes and bbox is not None:
                    cx = bbox[0] + bbox[2] / 2.0
                    cy = bbox[1] + bbox[3] / 2.0
                    instrument_info[instrument_classes[class_idx]] = {
                        'visible': True,
                        'bbox': bbox,
                        'centroid': [float(cx), float(cy)],
                    }

            # Instrument fields are None (no tracking data for arms)
            left_arm_tip = None
            right_arm_tip = None
            
            # ⚡ 跳过复杂的Grasper检测（耗时且对基本功能非必需）
            # 如需完整检测，设置 enable_detailed_grasper=True
            enable_detailed_grasper = False
            
            grasper_info = {
                'visible': False,
                'tip': None,
                'dir_unit': None,
                'contact': False,
                'contact_point': None,
                'local_boundary_points': None,
            }
            
            if enable_detailed_grasper:
                try:
                    # Grasper 类索引为 5，Gallbladder 为 10
                    grasper_mask = (seg_pred == 5).astype(np.uint8)
                    gb_mask = (seg_pred == 10).astype(np.uint8)
                    
                    if grasper_mask.sum() > 100:
                        grasper_info['visible'] = True
                        
                        # 1) 计算 Grasper tip（采用最大轮廓上 y 最大的点）
                        cnts, _ = cv2.findContours(grasper_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if cnts:
                            main_cnt = max(cnts, key=cv2.contourArea)
                            tip_pt = max(main_cnt[:, 0, :], key=lambda p: p[1])  # (x, y)
                            tip_x = float(tip_pt[0] * scale_x)
                            tip_y = float(tip_pt[1] * scale_y)
                            grasper_info['tip'] = [tip_x, tip_y]
                            
                            # 2) 杆方向：使用最小外接矩形主轴方向，并保证指向 tip
                            rect = cv2.minAreaRect(main_cnt)
                            (cx, cy), (w, h), angle = rect
                            if w >= h:
                                dir_vec = np.array([
                                    np.cos(np.deg2rad(angle)),
                                    np.sin(np.deg2rad(angle))
                                ])
                            else:
                                dir_vec = np.array([
                                    np.cos(np.deg2rad(angle + 90.0)),
                                    np.sin(np.deg2rad(angle + 90.0))
                                ])
                            tip_vec = np.array([tip_pt[0] - cx, tip_pt[1] - cy])
                            if np.dot(dir_vec, tip_vec) < 0:
                                dir_vec = -dir_vec
                            norm = np.linalg.norm(dir_vec)
                            if norm > 0:
                                dir_vec = dir_vec / norm
                                grasper_info['dir_unit'] = [float(dir_vec[0]), float(dir_vec[1])]
                            
                            # 3) 与胆囊的接触 / 近接判定，并提取非常靠近接触点的两个点位
                            if gb_mask.sum() > 0:
                                gb_cnts, _ = cv2.findContours(gb_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                                if gb_cnts:
                                    # 检测grasper和胆囊的重合区域
                                    overlap_mask = cv2.bitwise_and(grasper_mask, gb_mask)
                                    has_overlap = overlap_mask.sum() > 50  # 至少50像素重合
                                    
                                    # 找到所有胆囊边界点
                                    gb_pts = np.vstack(gb_cnts)[:, 0, :]
                                    dists = np.linalg.norm(gb_pts - tip_pt, axis=1)
                                    min_idx = int(np.argmin(dists))
                                    min_dist = float(dists[min_idx])
                                    cp = gb_pts[min_idx]
                                    cp_x = float(cp[0] * scale_x)
                                    cp_y = float(cp[1] * scale_y)
                                    
                                    # 阈值：大约半个 Grasper bbox 尺寸
                                    d_thresh = max(w, h) * 0.5 if (w and h) else 10.0
                                    if min_dist <= d_thresh or has_overlap:
                                        grasper_info['contact'] = True
                                        grasper_info['contact_point'] = [cp_x, cp_y]
                                        
                                        # 4) 只提取非常靠近接触点的两个点位（类似图中红色点）
                                        # 这两个点应该非常靠近grasper和胆囊的接触位置
                                        if has_overlap:
                                            # 如果有重合区域，找到重合区域边界上距离grasper tip最近的两个点
                                            overlap_cnts, _ = cv2.findContours(overlap_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                                            if overlap_cnts:
                                                overlap_pts = np.vstack(overlap_cnts)[:, 0, :]
                                                
                                                if len(overlap_pts) >= 2:
                                                    # 计算重合区域边界点到grasper tip的距离
                                                    overlap_dists = np.linalg.norm(overlap_pts - tip_pt, axis=1)
                                                    
                                                    # 找到距离最近的两个点（相接的两个点位，类似图中红色点）
                                                    sorted_indices = np.argsort(overlap_dists)
                                                    closest_two_indices = sorted_indices[:2]
                                                    junction_pts = overlap_pts[closest_two_indices]
                                                    
                                                    # 找到这两个点在胆囊边界上的最近邻点（确保是边界点）
                                                    junction_boundary_pts = []
                                                    for jp in junction_pts:
                                                        jp_dists = np.linalg.norm(gb_pts - jp, axis=1)
                                                        jp_nearest_idx = int(np.argmin(jp_dists))
                                                        junction_boundary_pts.append(gb_pts[jp_nearest_idx])
                                                    
                                                    # 只保留这两个点，转换为实际分辨率坐标
                                                    if len(junction_boundary_pts) == 2:
                                                        local_boundary_points = [
                                                            [float(pt[0] * scale_x), float(pt[1] * scale_y)]
                                                            for pt in junction_boundary_pts
                                                        ]
                                                        grasper_info['local_boundary_points'] = local_boundary_points
                                        
                                        # 如果没有重合区域或重合区域采样失败，使用接触点附近最近的两个边界点
                                        if grasper_info.get('local_boundary_points') is None:
                                            # 在接触点周围很小的半径内找两个最近的边界点
                                            very_close_radius = max(w, h) * 0.3 if (w and h) else 15.0  # 非常小的半径
                                            
                                            nearby_mask = dists <= very_close_radius
                                            nearby_pts = gb_pts[nearby_mask]
                                            
                                            if len(nearby_pts) >= 2:
                                                # 找到距离接触点最近的两个点
                                                nearby_dists = np.linalg.norm(nearby_pts - cp, axis=1)
                                                sorted_indices = np.argsort(nearby_dists)
                                                closest_two_indices = sorted_indices[:2]
                                                closest_two_pts = nearby_pts[closest_two_indices]
                                                
                                                local_boundary_points = [
                                                    [float(pt[0] * scale_x), float(pt[1] * scale_y)]
                                                    for pt in closest_two_pts
                                                ]
                                                grasper_info['local_boundary_points'] = local_boundary_points
                                            elif len(nearby_pts) == 1:
                                                # 如果只有一个点，使用接触点和这个点
                                                local_boundary_points = [
                                                    [cp_x, cp_y],
                                                    [float(nearby_pts[0][0] * scale_x), float(nearby_pts[0][1] * scale_y)]
                                                ]
                                                grasper_info['local_boundary_points'] = local_boundary_points
                except Exception:
                    # 任何错误都不影响主流程，保持 grasper_info 为默认值
                    pass
            
            # ⚡ 获取clarity（从缓存或回退到图片读取）
            clarity = 0.5  # Default
            if frame_idx in clarity_cache:
                # 使用预计算的clarity（快速模式）
                clarity = clarity_cache[frame_idx]
            else:
                # 回退到图片读取模式
                frame_path = None
                frame_patterns = [
                    f"{frame_idx:05d}.jpg",
                    f"{frame_idx:06d}.jpg",
                    f"frame_{frame_idx:05d}.jpg",
                    f"frame_{frame_idx:06d}.jpg",
                ]
                
                for pattern in frame_patterns:
                    test_path = video_frames_dir / pattern
                    if test_path.exists():
                        frame_path = test_path
                        break
                
                if frame_path and frame_path.exists():
                    frame = cv2.imread(str(frame_path))
                    if frame is not None:
                        clarity = self._compute_clarity_score(frame)
            
            # Assemble frame data（仅 13-class 胆囊格式）
            frame_data = {
                'frame_idx': int(frame_idx),
                't': round(float(timestamp), 1),
                'tissues': tissues,  # All 13 tissue classes information
                'clarity_score': round(float(clarity), 2),
            }
            # 将器械信息挂到单独字段，便于 LLM 使用
            if instrument_info:
                frame_data['instruments'] = instrument_info
            # Grasper 局部信息（用于牵拉检测）
            if grasper_info['visible'] or grasper_info['contact']:
                frame_data['grasper_info'] = grasper_info
            
            frames_data.append(frame_data)
        
        # 5. Event detection（牵拉事件）
        events = []
        if self.event_detection:
            print("\nDetecting traction events from Grasper...")
            # 牵拉事件完全由 Grasper 局部运动驱动
            events = self._detect_traction_from_lhook(
                frames_data,
                min_duration_frames=1,
                intensity_threshold=0.3,
            )

            print(f"   Detected {len(events)} traction events")
            
            # 标记帧中的牵拉信息
            if events:
                print(f"\nMarking frames with traction information...")
                self._mark_traction_in_frames(frames_data, events)
                print(f"   Marked {sum(1 for f in frames_data if f.get('has_traction'))} frames with active traction")
        
        # 6.5. 时序一致性过滤（去除孤立的误判帧）
        print("\nApplying temporal consistency filter...")
        tissues_to_filter = [
            'gallbladder', 
            'l_hook_electrocautery', 
            'cystic_duct', 
            'grasper',
            'hepatic_vein',
            'liver_ligament'
        ]
        self._filter_isolated_tissue_detections(
            frames_data, 
            tissue_types=tissues_to_filter,
            min_continuous_frames=2  # 孤立 1 帧会被过滤
        )
        
        # 7. Segment statistics (every 30 seconds)
        segment_duration = 30  # seconds
        num_segments = int(np.ceil(total_duration / segment_duration)) if total_duration > 0 else 0
        
        print(f"\nGenerating segment statistics (every {segment_duration}s)...")
        segment_stats = []
        
        for i in range(num_segments):
            start_time = i * segment_duration
            end_time = min((i + 1) * segment_duration, total_duration)
            
            stats = self._compute_segment_stats(frames_data, start_time, end_time)
            if stats:
                segment_stats.append(stats)
        
        # 8. Generate video state（仅 13-class 统计）
        tissue_stats = {}
        for class_name in TISSUE_CLASSES[1:]:  # Skip background
            tissue_key = class_name.lower().replace(' ', '_').replace('-', '_')
            visible_count = sum(
                1
                for f in frames_data
                if f.get('tissues', {}).get(tissue_key, {}).get('visible', False)
            )
            tissue_stats[f'{tissue_key}_visible_ratio'] = round(
                visible_count / len(frames_data), 2
            ) if frames_data else 0.0
        
        global_stats = {
            **tissue_stats,
            'avg_clarity': round(
                np.mean([f['clarity_score'] for f in frames_data]), 2
            ) if frames_data else 0.0,
        }
        
        video_state = {
            'video_id': self.video_name,
            'fps': fps,
            'duration_s': round(total_duration, 1),
            'total_frames': len(seg_frames),
            'sampled_frames': len(sampled_frames),
            'sampling_interval_s': self.sampling_interval,
            
            # Frame dimensions (for position description)
            'frame_width': int(actual_width),
            'frame_height': int(actual_height),
            
            # Core data: sampled frames
            'frames': frames_data,
            
            # Event list (key change points)
            'events': events,
            
            # Segment statistics (summary)
            'segment_stats': segment_stats,
            
            # Global statistics
            'global_stats': global_stats
        }
        
        # Add tissue_classes definition for cholecystectomy (13-class only)
        video_state['tissue_classes'] = TISSUE_CLASSES
        
        return video_state
    
    def export_from_segmentation_phase_only(self,
                                            segmentation_predictions_path: Path,
                                            video_frames_dir: Path,
                                            fps: float = 15.0) -> Optional[Dict]:
        """
        仅导出 PhaseAnalyzer 所需的最小分割特征（无清晰度、无全类 bbox、无牵拉事件）。
        比 export_from_segmentation_only 快得多，文件由后续 strip 为纯阶段时间轴。
        """
        print(f"\n[phase_only] Exporting minimal segmentation state (phase detection only)")
        TISSUE_CLASSES = [
            'Black Background', 'Abdominal Wall', 'Liver', 'Gastrointestinal Tract', 'Fat',
            'Grasper', 'Connective Tissue', 'Blood', 'Cystic Duct', 'L-hook Electrocautery',
            'Gallbladder', 'Hepatic Vein', 'Liver Ligament'
        ]
        PHASE_ONLY_INDICES = [2, 6, 8, 9, 10, 11, 12]  # liver, connective, cystic_duct, l_hook, gb, hepatic_vein, liver_ligament

        seg_data = np.load(segmentation_predictions_path, allow_pickle=True)
        vessel_predictions_raw = seg_data['predictions'].item()
        if 'fps' in seg_data:
            fps = float(seg_data['fps'])
            print(f"   Using FPS from predictions file: {fps}")

        vessel_predictions = {}
        for key, value in vessel_predictions_raw.items():
            if isinstance(key, (int, np.integer)):
                vessel_predictions[int(key)] = value
            elif isinstance(key, str) and key.isdigit():
                vessel_predictions[int(key)] = value
            else:
                try:
                    vessel_predictions[int(key)] = value
                except (ValueError, TypeError):
                    print(f"  Warning: Skipping non-numeric segmentation key: {key}")

        if not vessel_predictions:
            print("ERROR: No segmentation predictions found")
            return None

        seg_frames = sorted(vessel_predictions.keys())
        total_duration = max(seg_frames) / fps if fps > 0 else 0
        sampled_frames = seg_frames

        actual_height, actual_width = 1080, 1920
        seg_height, seg_width = None, None
        if sampled_frames:
            first_vessel_pred = vessel_predictions[sampled_frames[0]]
            seg_height, seg_width = first_vessel_pred.shape[:2]
            frame_patterns = [
                f"{sampled_frames[0]:05d}.jpg",
                f"{sampled_frames[0]:06d}.jpg",
                f"frame_{sampled_frames[0]:05d}.jpg",
                f"frame_{sampled_frames[0]:06d}.jpg",
            ]
            for pattern in frame_patterns:
                frame_path = video_frames_dir / pattern
                if frame_path.exists():
                    first_frame = cv2.imread(str(frame_path))
                    if first_frame is not None:
                        actual_height, actual_width = first_frame.shape[:2]
                        break

        scale_x = 1.0
        scale_y = 1.0
        if seg_height and seg_width:
            scale_x = actual_width / seg_width
            scale_y = actual_height / seg_height

        frames_data: List[Dict] = []
        for frame_idx in tqdm(sampled_frames, desc="[phase_only] frames"):
            timestamp = frame_idx / fps if fps > 0 else 0.0
            seg_pred = vessel_predictions[frame_idx]
            tissues: Dict = {}

            for class_idx in PHASE_ONLY_INDICES:
                class_name = TISSUE_CLASSES[class_idx]
                tissue_key = class_name.lower().replace(' ', '_').replace('-', '_')
                class_mask = (seg_pred == class_idx).astype(np.uint8)
                min_pixels = 100
                visible = bool(class_mask.sum() > min_pixels)
                bbox_raw = None
                bbox = None
                if visible:
                    bbox_raw = self._extract_bbox(class_mask)
                    if bbox_raw:
                        bbox = [
                            int(bbox_raw[0] * scale_x),
                            int(bbox_raw[1] * scale_y),
                            int(bbox_raw[2] * scale_x),
                            int(bbox_raw[3] * scale_y),
                        ]
                tissue_entry: Dict = {
                    'visible': visible,
                    'bbox': bbox,
                    'pixel_count': int(class_mask.sum()),
                }
                if visible and class_idx == 10:
                    M = cv2.moments(class_mask)
                    if M["m00"] > 0:
                        cx = M["m10"] / M["m00"]
                        cy = M["m01"] / M["m00"]
                        area = M["m00"]
                        perimeter = self._compute_perimeter(class_mask)
                        tissue_entry['geometry'] = {
                            'centroid': [float(cx * scale_x), float(cy * scale_y)],
                            'area_px': float(area * scale_x * scale_y),
                            'perimeter_px': perimeter * max(scale_x, scale_y),
                        }
                tissues[tissue_key] = tissue_entry

            frames_data.append({
                'frame_idx': int(frame_idx),
                't': round(float(timestamp), 1),
                'tissues': tissues,
            })

        tissues_to_filter = [
            'gallbladder', 'l_hook_electrocautery', 'cystic_duct', 'hepatic_vein', 'liver_ligament'
        ]
        self._filter_isolated_tissue_detections(frames_data, tissue_types=tissues_to_filter, min_continuous_frames=2)

        return {
            'video_id': self.video_name,
            'fps': fps,
            'duration_s': round(total_duration, 1),
            'total_frames': len(seg_frames),
            'sampled_frames': len(sampled_frames),
            'sampling_interval_s': self.sampling_interval,
            'frame_width': int(actual_width),
            'frame_height': int(actual_height),
            'export_profile': 'phase_only_raw',
            'cv_assist_export': False,
            'frames': frames_data,
            'events': [],
            'segment_stats': [],
            'global_stats': {},
        }
    
    def export_from_tracking_only(self, 
                                  tracking_results_path: Path,
                                  video_frames_dir: Path,
                                  fps: float = 15.0) -> Dict:
        """
        仅从追踪结果导出（当没有分割数据时）
        
        逻辑与 export_from_combined 类似，但血管字段为 None
        """
        print(f"\nExporting optimized video state (tracking data only)")
        print(f"   Sampling interval: {self.sampling_interval}s")
        
        # 加载追踪结果
        masks_file = tracking_results_path / "masks.npz"
        print(f"  Loading tracking masks from: {masks_file}")
        
        if not masks_file.exists():
            print(f"ERROR: Masks file not found: {masks_file}")
            return None
        
        track_data = np.load(masks_file, allow_pickle=True)
        all_keys = list(track_data.keys())
        print(f"  Loaded npz file, total keys: {len(all_keys)}, sample keys: {all_keys[:10]}")
        
        # 兼容不同的 npz 格式
        instrument_masks = {}
        if 'video_segments' in track_data:
            instrument_masks = track_data['video_segments'].item()
            print(f"  Using 'video_segments' format, found {len(instrument_masks)} frames")
        elif 'masks' in track_data:
            instrument_masks = track_data['masks'].item()
            print(f"  Using 'masks' format, found {len(instrument_masks)} frames")
        else:
            # 检查格式：可能是 frame_00000 或直接是数字字符串 "0", "1", "2"
            sample_key = all_keys[0] if all_keys else None
            print(f"  Detected custom format, sample key: '{sample_key}'")
            
            for key in track_data.keys():
                try:
                    if key.startswith('frame_'):
                        # frame_00000 format
                        frame_num = int(key.split('_')[1])
                        # Note: each value is 0-D numpy array (dtype=object), need .item() to extract dict
                        instrument_masks[frame_num] = track_data[key].item()
                    elif key.isdigit():
                        # 直接是数字字符串格式 "0", "1", "2" (tracking/api.py 保存的格式)
                        frame_num = int(key)
                        # 值可能是字典或 numpy array，需要处理
                        value = track_data[key]
                        if isinstance(value, np.ndarray) and value.dtype == object:
                            instrument_masks[frame_num] = value.item()
                        else:
                            instrument_masks[frame_num] = value
                    else:
                        print(f"  Warning: Unknown key format '{key}', skipping")
                        continue
                except (ValueError, IndexError, AttributeError) as e:
                    print(f"  Warning: Failed to parse key '{key}': {e}")
                    continue
            
            print(f"  Parsed {len(instrument_masks)} frames from custom format")
        
        common_frames = sorted(instrument_masks.keys())
        
        if not common_frames:
            print(f"ERROR: No frames found in tracking results")
            print(f"  Available keys in npz: {list(track_data.keys())[:20]}")
            return None
        
        print(f"  Found {len(common_frames)} frames in tracking results (range: {min(common_frames)}-{max(common_frames)})")
        
        total_duration = max(common_frames) / fps
        
        # 智能采样
        sampling_step = int(self.sampling_interval * fps)
        sampled_frames = common_frames[::sampling_step]
        
        print(f"\nData statistics:")
        print(f"   Total frames: {len(common_frames)}")
        print(f"   Sampled frames: {len(sampled_frames)} (compression: {100*(1-len(sampled_frames)/len(common_frames)):.1f}%)")
        
        # 处理采样帧
        frames_data = []
        
        for frame_idx in tqdm(sampled_frames, desc="Processing sampled frames"):
            timestamp = frame_idx / fps
            
            # 获取器械掩码
            frame_instruments = instrument_masks[frame_idx]
            
            # 计算器械位置
            left_arm_tip = None
            right_arm_tip = None
            
            # 处理器械掩码（字典格式：{1: bool_array, 2: bool_array}）
            if isinstance(frame_instruments, dict):
                if 1 in frame_instruments:
                    mask1 = frame_instruments[1].squeeze()  # 去除多余维度
                    if mask1.sum() > 0:
                        mask1_uint8 = mask1.astype(np.uint8)
                        M = cv2.moments(mask1_uint8)
                        if M["m00"] > 0:
                            left_arm_tip = [int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])]
                
                if 2 in frame_instruments:
                    mask2 = frame_instruments[2].squeeze()
                    if mask2.sum() > 0:
                        mask2_uint8 = mask2.astype(np.uint8)
                        M = cv2.moments(mask2_uint8)
                        if M["m00"] > 0:
                            right_arm_tip = [int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])]
            
            # 读取帧图像计算清晰度
            frame_path = video_frames_dir / f"{frame_idx:05d}.jpg"
            clarity = 0.5
            
            if frame_path.exists():
                frame = cv2.imread(str(frame_path))
                if frame is not None:
                    clarity = self._compute_clarity_score(frame)
            
            frame_data = {
                'frame_idx': frame_idx,
                't': round(timestamp, 1),
                'ima_visible': None,  # 没有分割数据
                'imv_visible': None,
                'ureter_visible': None,  # 没有分割数据
                'bleeding': False,  # Default: no bleeding detected (can be manually set to True)
                'ima_bbox': None,
                'imv_bbox': None,
                'ureter_bbox': None,  # 没有分割数据
                'left_arm_tip': left_arm_tip,
                'right_arm_tip': right_arm_tip,
                'clarity_score': round(clarity, 2),
            }
            
            frames_data.append(frame_data)
        
        # 时间段统计
        segment_duration = 30
        num_segments = int(np.ceil(total_duration / segment_duration))
        segment_stats = []
        
        for i in range(num_segments):
            start_time = i * segment_duration
            end_time = min((i + 1) * segment_duration, total_duration)
            stats = self._compute_segment_stats(frames_data, start_time, end_time)
            if stats:
                segment_stats.append(stats)
        
        video_state = {
            'video_id': self.video_name,
            'fps': fps,
            'duration_s': round(total_duration, 1),
            'total_frames': len(common_frames),
            'sampled_frames': len(sampled_frames),
            'sampling_interval_s': self.sampling_interval,
            'frames': frames_data,
            'events': [],
            'segment_stats': segment_stats,
            'global_stats': {
                'bleeding_ratio': round(sum(1 for f in frames_data if f.get('bleeding', False)) / len(frames_data), 2) if frames_data else 0.0,
                'avg_clarity': round(np.mean([f['clarity_score'] for f in frames_data]), 2),
                'left_arm_active_ratio': round(sum(1 for f in frames_data if f['left_arm_tip']) / len(frames_data), 2),
                'right_arm_active_ratio': round(sum(1 for f in frames_data if f['right_arm_tip']) / len(frames_data), 2),
            }
        }
        
        return video_state
    
    def save_state(self, video_state: Dict, output_path: Path):
        """Save video state to JSON"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(video_state, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
        
        print(f"\nOptimized video state saved: {output_path}")
        print(f"   Sampled frames: {video_state['sampled_frames']} / {video_state['total_frames']}")
        print(f"   Events: {len(video_state.get('events', []))}")
        print(f"   Segment statistics: {len(video_state.get('segment_stats', []))}")
        print(f"   File size: {output_path.stat().st_size / 1024:.1f} KB")
    
    def export_from_4class_segmentation(self,
                                       segmentation_predictions_path: Path,
                                       video_frames_dir: Path,
                                       fps: float = 15.0) -> Dict:
        """
        Export video state from 4-class segmentation data (Background, IMA, IMV, Ureter)
        This matches the Primo AI project format
        
        Args:
            segmentation_predictions_path: Path to segmentation predictions file (predictions.npz)
            video_frames_dir: Directory containing video frames
            fps: Original video FPS
        
        Returns:
            Video state dictionary with IMA/IMV/Ureter information (simplified format)
        """
        print(f"\nExporting video state from 4-class segmentation (Background, IMA, IMV, Ureter)")
        print(f"   Sampling interval: {self.sampling_interval}s")
        print(f"   Event detection: {'enabled' if self.event_detection else 'disabled'}")
        
        # 4类组织定义：Background=0, IMA=1, IMV=2, Ureter=3
        TISSUE_CLASSES = ['Background', 'IMA', 'IMV', 'Ureter']
        
        # 1. Load segmentation predictions
        seg_data = np.load(segmentation_predictions_path, allow_pickle=True)
        vessel_predictions_raw = seg_data['predictions'].item()
        
        # Get original FPS from saved data (if available)
        if 'fps' in seg_data:
            fps = float(seg_data['fps'])
            print(f"   Using FPS from predictions file: {fps}")
        
        # Ensure segmentation prediction keys are integers
        vessel_predictions = {}
        for key, value in vessel_predictions_raw.items():
            if isinstance(key, (int, np.integer)):
                vessel_predictions[int(key)] = value
            elif isinstance(key, str) and key.isdigit():
                vessel_predictions[int(key)] = value
            else:
                try:
                    vessel_predictions[int(key)] = value
                except (ValueError, TypeError):
                    print(f"  Warning: Skipping non-numeric segmentation key: {key}")
        
        print(f"  Loaded {len(vessel_predictions)} segmentation predictions")
        
        if not vessel_predictions:
            print("ERROR: No segmentation predictions found")
            return None
        
        # 2. Get all frame indices
        seg_frames = sorted(vessel_predictions.keys())
        
        print(f"  Segmentation frames: {min(seg_frames)} to {max(seg_frames)}, total {len(seg_frames)} frames")
        
        total_duration = max(seg_frames) / fps if fps > 0 else 0
        
        # 3. Use all frames (already sampled during segmentation)
        sampled_frames = seg_frames
        
        print(f"\nData statistics:")
        print(f"   Total frames: {len(seg_frames)}")
        print(f"   Sampled frames: {len(sampled_frames)}")
        print(f"   Video duration: {total_duration:.1f}s")
        print(f"   Tissue classes: 4 classes (Background, IMA, IMV, Ureter)")
        
        # 4. Process frames
        frames_data = []
        
        # Get actual frame dimensions
        actual_height, actual_width = 1080, 1920  # Default
        seg_height, seg_width = None, None
        
        # Try to get dimensions from first prediction
        if sampled_frames:
            first_vessel_pred = vessel_predictions[sampled_frames[0]]
            seg_height, seg_width = first_vessel_pred.shape[:2]
            
            # Try to get actual frame dimensions from video_frames_dir
            frame_patterns = [
                f"{sampled_frames[0]:05d}.jpg",
                f"{sampled_frames[0]:06d}.jpg",
                f"frame_{sampled_frames[0]:05d}.jpg",
                f"frame_{sampled_frames[0]:06d}.jpg",
            ]
            
            for pattern in frame_patterns:
                frame_path = video_frames_dir / pattern
                if frame_path.exists():
                    first_frame = cv2.imread(str(frame_path))
                    if first_frame is not None:
                        actual_height, actual_width = first_frame.shape[:2]
                        break
        
        # Calculate scaling factors
        scale_x = 1.0
        scale_y = 1.0
        if seg_height and seg_width:
            scale_x = actual_width / seg_width
            scale_y = actual_height / seg_height
            
            print(f"   Coordinate system alignment:")
            print(f"   - Segmentation resolution: {seg_width}x{seg_height}")
            print(f"   - Actual frame resolution: {actual_width}x{actual_height}")
            print(f"   - Scale factors: x={scale_x:.2f}, y={scale_y:.2f}")
        
        for frame_idx in tqdm(sampled_frames, desc="Processing frames"):
            timestamp = frame_idx / fps if fps > 0 else 0.0
            
            # Get segmentation prediction (4/5-class mask)
            seg_pred = vessel_predictions[frame_idx]
            
            # Extract information for IMA (class 1), IMV (class 2), Ureter (class 3),
            # and optionally Hypogastric Nerves (class 4, if present)
            # IMA
            ima_mask = (seg_pred == 1).astype(np.uint8)
            ima_visible = bool(ima_mask.sum() > 100)  # threshold: at least 100 pixels
            ima_bbox = None
            ima_geometry = None
            if ima_visible:
                bbox_raw = self._extract_bbox(ima_mask)
                if bbox_raw:
                    ima_bbox = [
                        int(bbox_raw[0] * scale_x),
                        int(bbox_raw[1] * scale_y),
                        int(bbox_raw[2] * scale_x),
                        int(bbox_raw[3] * scale_y)
                    ]
                
                # Extract geometry features for traction detection
                ima_geometry_raw = self._extract_geometry_features(ima_mask)
                if ima_geometry_raw:
                    # Scale the geometry features
                    ima_geometry = {
                        'centroid': [ima_geometry_raw['centroid'][0] * scale_x, 
                                    ima_geometry_raw['centroid'][1] * scale_y],
                        'orientation_deg': ima_geometry_raw['orientation_deg'],
                        'major_axis_length_px': ima_geometry_raw['major_axis_length_px'] * max(scale_x, scale_y),
                        'minor_axis_length_px': ima_geometry_raw['minor_axis_length_px'] * max(scale_x, scale_y),
                        'elongation_ratio': ima_geometry_raw['elongation_ratio'],
                        'area_px': ima_geometry_raw['area_px'] * scale_x * scale_y
                    }
            
            # IMV
            imv_mask = (seg_pred == 2).astype(np.uint8)
            imv_visible = bool(imv_mask.sum() > 100)
            imv_bbox = None
            imv_geometry = None
            if imv_visible:
                bbox_raw = self._extract_bbox(imv_mask)
                if bbox_raw:
                    imv_bbox = [
                        int(bbox_raw[0] * scale_x),
                        int(bbox_raw[1] * scale_y),
                        int(bbox_raw[2] * scale_x),
                        int(bbox_raw[3] * scale_y)
                    ]
                
                # Extract geometry features for traction detection
                imv_geometry_raw = self._extract_geometry_features(imv_mask)
                if imv_geometry_raw:
                    # Scale the geometry features
                    imv_geometry = {
                        'centroid': [imv_geometry_raw['centroid'][0] * scale_x, 
                                    imv_geometry_raw['centroid'][1] * scale_y],
                        'orientation_deg': imv_geometry_raw['orientation_deg'],
                        'major_axis_length_px': imv_geometry_raw['major_axis_length_px'] * max(scale_x, scale_y),
                        'minor_axis_length_px': imv_geometry_raw['minor_axis_length_px'] * max(scale_x, scale_y),
                        'elongation_ratio': imv_geometry_raw['elongation_ratio'],
                        'area_px': imv_geometry_raw['area_px'] * scale_x * scale_y
                    }
            
            # Ureter
            ureter_mask = (seg_pred == 3).astype(np.uint8)
            ureter_visible = bool(ureter_mask.sum() > 100)
            ureter_bbox = None
            ureter_geometry = None
            if ureter_visible:
                bbox_raw = self._extract_bbox(ureter_mask)
                if bbox_raw:
                    ureter_bbox = [
                        int(bbox_raw[0] * scale_x),
                        int(bbox_raw[1] * scale_y),
                        int(bbox_raw[2] * scale_x),
                        int(bbox_raw[3] * scale_y)
                    ]
                
                # Extract geometry features for traction detection
                ureter_geometry_raw = self._extract_geometry_features(ureter_mask)
                if ureter_geometry_raw:
                    # Scale the geometry features
                    ureter_geometry = {
                        'centroid': [ureter_geometry_raw['centroid'][0] * scale_x, 
                                    ureter_geometry_raw['centroid'][1] * scale_y],
                        'orientation_deg': ureter_geometry_raw['orientation_deg'],
                        'major_axis_length_px': ureter_geometry_raw['major_axis_length_px'] * max(scale_x, scale_y),
                        'minor_axis_length_px': ureter_geometry_raw['minor_axis_length_px'] * max(scale_x, scale_y),
                        'elongation_ratio': ureter_geometry_raw['elongation_ratio'],
                        'area_px': ureter_geometry_raw['area_px'] * scale_x * scale_y
                    }
            
            # Hypogastric nerves (optional 5th class)
            hypogastric_mask = (seg_pred == 4).astype(np.uint8) if seg_pred.max() >= 4 else None
            hypogastric_visible = False
            hypogastric_bbox = None
            hypogastric_geometry = None
            if hypogastric_mask is not None:
                hypogastric_visible = bool(hypogastric_mask.sum() > 100)
                if hypogastric_visible:
                    bbox_raw = self._extract_bbox(hypogastric_mask)
                    if bbox_raw:
                        hypogastric_bbox = [
                            int(bbox_raw[0] * scale_x),
                            int(bbox_raw[1] * scale_y),
                            int(bbox_raw[2] * scale_x),
                            int(bbox_raw[3] * scale_y)
                        ]
                    
                    hypogastric_geometry_raw = self._extract_geometry_features(hypogastric_mask)
                    if hypogastric_geometry_raw:
                        hypogastric_geometry = {
                            'centroid': [hypogastric_geometry_raw['centroid'][0] * scale_x,
                                         hypogastric_geometry_raw['centroid'][1] * scale_y],
                            'orientation_deg': hypogastric_geometry_raw['orientation_deg'],
                            'major_axis_length_px': hypogastric_geometry_raw['major_axis_length_px'] * max(scale_x, scale_y),
                            'minor_axis_length_px': hypogastric_geometry_raw['minor_axis_length_px'] * max(scale_x, scale_y),
                            'elongation_ratio': hypogastric_geometry_raw['elongation_ratio'],
                            'area_px': hypogastric_geometry_raw['area_px'] * scale_x * scale_y
                        }
            
            # Instruments (optional 6th class in segmentation)
            # Performance optimization: only use connected components if mask is not too large
            # For very large masks (covering most of frame), use simple bbox method
            instrument_mask = (seg_pred == 5).astype(np.uint8) if seg_pred.max() >= 5 else None
            instrument_visible = False
            instruments = []  # List of individual instrument instances
            
            if instrument_mask is not None and instrument_mask.sum() > 100:
                instrument_visible = True
                
                # Quick check: if mask covers more than 50% of frame, likely single large instrument
                # Use fast simple method instead of expensive connected components
                mask_area_ratio = instrument_mask.sum() / (instrument_mask.shape[0] * instrument_mask.shape[1])
                use_connected_components = mask_area_ratio < 0.5  # Only use CC if mask < 50% of frame
                
                if use_connected_components:
                    # Use connected components to find individual instrument instances
                    # Simplified: only extract bbox, no complex geometry calculations
                    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                        instrument_mask, connectivity=8
                    )
                    
                    # Process each connected component (skip label 0 which is background)
                    for label_id in range(1, num_labels):
                        # Get stats for this component directly from connectedComponentsWithStats
                        area = stats[label_id, cv2.CC_STAT_AREA]
                        
                        # Filter out very small components (noise)
                        if area < 100:  # Minimum 100 pixels
                            continue
                        
                        # Extract bbox directly from stats (much faster than recalculating)
                        x = stats[label_id, cv2.CC_STAT_LEFT]
                        y = stats[label_id, cv2.CC_STAT_TOP]
                        w = stats[label_id, cv2.CC_STAT_WIDTH]
                        h = stats[label_id, cv2.CC_STAT_HEIGHT]
                        
                        bbox = [
                            int(x * scale_x),
                            int(y * scale_y),
                            int(w * scale_x),
                            int(h * scale_y)
                        ]
                        
                        # Calculate centroid from bbox (simple and fast)
                        centroid = [
                            bbox[0] + bbox[2] / 2,
                            bbox[1] + bbox[3] / 2
                        ]
                        
                        # Simplified: only store bbox and centroid for instruments
                        instruments.append({
                            'bbox': bbox,
                            'centroid': centroid
                        })
                else:
                    # Fast path: single large instrument, use simple bbox method
                    bbox_raw = self._extract_bbox(instrument_mask)
                    if bbox_raw:
                        bbox = [
                            int(bbox_raw[0] * scale_x),
                            int(bbox_raw[1] * scale_y),
                            int(bbox_raw[2] * scale_x),
                            int(bbox_raw[3] * scale_y)
                        ]
                        
                        # Calculate centroid from bbox
                        centroid = [
                            bbox[0] + bbox[2] / 2,
                            bbox[1] + bbox[3] / 2
                        ]
                        
                        instruments.append({
                            'bbox': bbox,
                            'centroid': centroid
                        })
                
            
            # Instrument fields (no tracking data available)
            left_arm_tip = None
            right_arm_tip = None
            
            # Read frame image to calculate clarity
            clarity = 0.5  # Default
            frame_path = None
            
            frame_patterns = [
                f"{frame_idx:05d}.jpg",
                f"{frame_idx:06d}.jpg",
                f"frame_{frame_idx:05d}.jpg",
                f"frame_{frame_idx:06d}.jpg",
            ]
            
            for pattern in frame_patterns:
                test_path = video_frames_dir / pattern
                if test_path.exists():
                    frame_path = test_path
                    break
            
            if frame_path and frame_path.exists():
                frame = cv2.imread(str(frame_path))
                if frame is not None:
                    clarity = self._compute_clarity_score(frame)
            
            # Assemble frame data (simplified format matching Primo AI,
            # with additional hypogastric_nerves fields if available)
            frame_data = {
                'frame_idx': int(frame_idx),
                't': round(float(timestamp), 1),
                'ima_visible': ima_visible,
                'imv_visible': imv_visible,
                'ureter_visible': ureter_visible,
                'ima_bbox': ima_bbox,
                'imv_bbox': imv_bbox,
                'ureter_bbox': ureter_bbox,
                'ima_geometry': ima_geometry,
                'imv_geometry': imv_geometry,
                'ureter_geometry': ureter_geometry,
                'hypogastric_visible': hypogastric_visible,
                'hypogastric_bbox': hypogastric_bbox,
                'hypogastric_geometry': hypogastric_geometry,
                'instrument_visible': instrument_visible,
                'instrument_count': len(instruments),  # Number of individual instruments
                'instruments': instruments,  # List of individual instrument instances, each with bbox and centroid
                'left_arm_tip': left_arm_tip,
                'right_arm_tip': right_arm_tip,
                'clarity_score': round(float(clarity), 2),
            }
            
            frames_data.append(frame_data)
        
        # 5. Temporal smoothing and dynamics computation
        has_geometry = any(
            f.get('ima_geometry') or f.get('imv_geometry') or f.get('ureter_geometry') or f.get('hypogastric_geometry')
            for f in frames_data
        )
        if has_geometry:
            print("\nApplying temporal smoothing and computing dynamics...")
            self._apply_temporal_smoothing(frames_data, alpha=0.3)
            self._compute_dynamics(frames_data)
            print(f"   Completed dynamics computation for {len(frames_data)} frames")
        
        # 6. Event detection (including traction)
        events = []
        if self.event_detection:
            print("\nDetecting key events (including traction)...")
            # Detect traction events first
            if has_geometry:
                traction_events = self._detect_traction_events(frames_data, min_duration_frames=2, intensity_threshold=0.3)
                events.extend(traction_events)
                print(f"   - Traction events: {len(traction_events)}")
            
            # Detect IMA/IMV/Ureter appearance/disappearance
            for i in range(1, len(frames_data)):
                curr = frames_data[i]
                prev = frames_data[i-1]
                
                # IMA events
                if curr['ima_visible'] and not prev['ima_visible']:
                    events.append({
                        'type': 'ima_appear',
                        'frame_idx': curr['frame_idx'],
                        't': curr['t'],
                        'description': 'IMA appears'
                    })
                elif not curr['ima_visible'] and prev['ima_visible']:
                    events.append({
                        'type': 'ima_disappear',
                        'frame_idx': curr['frame_idx'],
                        't': curr['t'],
                        'description': 'IMA disappears'
                    })
                
                # IMV events
                if curr['imv_visible'] and not prev['imv_visible']:
                    events.append({
                        'type': 'imv_appear',
                        'frame_idx': curr['frame_idx'],
                        't': curr['t'],
                        'description': 'IMV appears'
                    })
                elif not curr['imv_visible'] and prev['imv_visible']:
                    events.append({
                        'type': 'imv_disappear',
                        'frame_idx': curr['frame_idx'],
                        't': curr['t'],
                        'description': 'IMV disappears'
                    })
                
                # Ureter events
                if curr['ureter_visible'] and not prev['ureter_visible']:
                    events.append({
                        'type': 'ureter_appear',
                        'frame_idx': curr['frame_idx'],
                        't': curr['t'],
                        'description': 'Ureter appears'
                    })
                elif not curr['ureter_visible'] and prev['ureter_visible']:
                    events.append({
                        'type': 'ureter_disappear',
                        'frame_idx': curr['frame_idx'],
                        't': curr['t'],
                        'description': 'Ureter disappears'
                    })
                
                # Hypogastric nerves events
                if curr.get('hypogastric_visible') and not prev.get('hypogastric_visible'):
                    events.append({
                        'type': 'hypogastric_appear',
                        'frame_idx': curr['frame_idx'],
                        't': curr['t'],
                        'description': 'Hypogastric nerves appear'
                    })
                elif not curr.get('hypogastric_visible') and prev.get('hypogastric_visible'):
                    events.append({
                        'type': 'hypogastric_disappear',
                        'frame_idx': curr['frame_idx'],
                        't': curr['t'],
                        'description': 'Hypogastric nerves disappear'
                    })
            
            print(f"   Detected {len(events)} total key events")
        
        # 6.5. Mark frames with traction information
        traction_events = [e for e in events if e.get('type') == 'traction']
        if traction_events:
            print(f"\nMarking frames with traction information...")
            self._mark_traction_in_frames(frames_data, traction_events)
            print(f"   Marked {sum(1 for f in frames_data if f.get('has_traction'))} frames with active traction")
        
        # 7. Generate video state (simplified format)
        ima_visible_count = sum(1 for f in frames_data if f['ima_visible'])
        imv_visible_count = sum(1 for f in frames_data if f['imv_visible'])
        ureter_visible_count = sum(1 for f in frames_data if f['ureter_visible'])
        hypogastric_visible_count = sum(1 for f in frames_data if f.get('hypogastric_visible'))
        instrument_visible_count = sum(1 for f in frames_data if f.get('instrument_visible'))
        
        video_state = {
            'video_id': self.video_name,
            'fps': fps,
            'duration_s': round(total_duration, 1),
            'total_frames': len(seg_frames),
            'sampled_frames': len(sampled_frames),
            'sampling_interval_s': self.sampling_interval,
            
            # Frame dimensions (for precise position description)
            'frame_width': int(actual_width),
            'frame_height': int(actual_height),
            
            # Core data: sampled frames (simplified IMA/IMV/Ureter format)
            'frames': frames_data,
            
            # Event list
            'events': events,
            
            # Segment statistics (placeholder for future use)
            'segment_stats': [],
            
            # Global statistics
            'global_stats': {
                'ima_visible_ratio': round(ima_visible_count / len(frames_data), 2) if frames_data else 0.0,
                'imv_visible_ratio': round(imv_visible_count / len(frames_data), 2) if frames_data else 0.0,
                'ureter_visible_ratio': round(ureter_visible_count / len(frames_data), 2) if frames_data else 0.0,
                'hypogastric_visible_ratio': round(hypogastric_visible_count / len(frames_data), 2) if frames_data else 0.0,
                'instrument_visible_ratio': round(instrument_visible_count / len(frames_data), 2) if frames_data else 0.0,
                'avg_clarity': round(np.mean([f['clarity_score'] for f in frames_data]), 2) if frames_data else 0.0,
            }
        }
        
        return video_state
    
    def export_from_video_fast(self,
                               segmentation_predictions_path: Path,
                               video_path: Path,
                               tracking_results_path: Optional[Path] = None,
                               fps: float = 15.0,
                               task: str = 'cholecystectomy') -> Dict:
        """
        ⚡ 快速导出：从视频文件直接读取帧（比从图片文件快10-15倍）
        
        核心优化：
        1. 从视频顺序读取帧，而不是从磁盘随机读取图片文件
        2. 预先计算所有clarity scores，一次性完成
        3. 减少磁盘I/O次数
        
        Args:
            segmentation_predictions_path: 分割预测 .npz 文件路径
            video_path: 原始视频文件路径
            tracking_results_path: 追踪结果 .npz 文件路径（可选）
            fps: 视频帧率
            task: 任务类型 ('cholecystectomy' 或 'primo')
        
        Returns:
            视频状态字典
        """
        # 加载分割预测
        seg_data = np.load(segmentation_predictions_path)
        vessel_predictions = seg_data['predictions']
        total_frames = len(vessel_predictions)
        
        # 计算采样帧
        duration_s = total_frames / fps
        sampled_frames = self._compute_sampled_frames(total_frames, fps, duration_s)
        
        print(f"⚡ 快速模式：从视频读取 {len(sampled_frames)}/{total_frames} 帧")
        
        # ============ 步骤1：预先计算所有clarity scores（顺序读取视频）============
        print("计算clarity scores...")
        clarity_scores = {}
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"⚠️  无法打开视频文件，使用默认clarity值")
            clarity_scores = {idx: 0.75 for idx in sampled_frames}
        else:
            for frame_idx in tqdm(sampled_frames, desc="Computing clarity"):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret and frame is not None:
                    # 计算clarity（唯一需要原始图像的地方）
                    clarity_scores[frame_idx] = self._compute_clarity_score(frame)
                else:
                    clarity_scores[frame_idx] = 0.75  # 默认值
            
            cap.release()
        
        # ============ 步骤2：加载追踪数据（如果有）============
        instrument_masks = None
        if tracking_results_path and tracking_results_path.exists():
            tracking_data = np.load(tracking_results_path, allow_pickle=True)
            if 'predictions' in tracking_data:
                instrument_masks = tracking_data['predictions']
        
        # ============ 步骤3：构建JSON（不再需要读取图片）============
        frames_data = []
        
        # 根据任务类型选择处理方法
        if task == 'cholecystectomy':
            # 13-class 胆囊分割
            for frame_idx in tqdm(sampled_frames, desc="Building JSON"):
                timestamp = frame_idx / fps if fps > 0 else 0.0
                seg_pred = vessel_predictions[frame_idx]
                clarity = clarity_scores.get(frame_idx, 0.75)
                
                # 提取组织信息
                tissues = self._extract_cholecyst_tissues_fast(seg_pred, frame_idx, instrument_masks)
                
                frame_data = {
                    'frame_idx': int(frame_idx),
                    't': round(float(timestamp), 1),
                    'tissues': tissues,
                    'clarity_score': round(float(clarity), 2),
                }
                
                frames_data.append(frame_data)
        
        else:  # primo task
            # 4/5-class IMA/IMV/Ureter/Hypogastric分割
            for frame_idx in tqdm(sampled_frames, desc="Building JSON"):
                timestamp = frame_idx / fps if fps > 0 else 0.0
                seg_pred = vessel_predictions[frame_idx]
                clarity = clarity_scores.get(frame_idx, 0.75)
                
                # 提取血管信息
                vessels = self._extract_vessels_fast(seg_pred, frame_idx, instrument_masks)
                
                frame_data = {
                    'frame_idx': int(frame_idx),
                    't': round(float(timestamp), 1),
                    **vessels,
                    'clarity_score': round(float(clarity), 2),
                }
                
                frames_data.append(frame_data)
        
        # ============ 步骤4：后处理和统计============
        # Phase检测
        for frame_data in frames_data:
            phase, confidence = self._detect_phase(frame_data, task)
            frame_data['phase'] = phase
            frame_data['phase_confidence'] = confidence
        
        # 统计
        stats = self._compute_global_stats(frames_data, task)
        
        return {
            'video_id': self.video_name,
            'fps': fps,
            'duration_s': round(duration_s, 1),
            'total_frames': total_frames,
            'sampled_frames': len(frames_data),
            'sampling_interval_s': self.sampling_interval,
            'frames': frames_data,
            **stats
        }
    
    def _extract_cholecyst_tissues_fast(self, seg_pred: np.ndarray, frame_idx: int, 
                                       instrument_masks: Optional[np.ndarray]) -> Dict:
        """快速提取胆囊分割组织信息（简化几何计算）"""
        tissues = {}
        
        # 13 classes
        tissue_mapping = {
            1: 'abdominal_wall',
            2: 'liver',
            3: 'gastrointestinal_tract',
            4: 'fat',
            5: 'grasper',
            6: 'connective_tissue',
            7: 'blood',
            8: 'cystic_duct',
            9: 'l_hook_electrocautery',
            10: 'gallbladder',
            11: 'hepatic_vein',
            12: 'liver_ligament',
            13: 'specimen_bag'
        }
        
        for class_id, tissue_name in tissue_mapping.items():
            mask = (seg_pred == class_id).astype(np.uint8)
            pixel_count = int(mask.sum())
            visible = pixel_count > 100
            
            if visible:
                bbox = self._extract_bbox(mask)
                
                # ⚡ 简化几何计算：只计算重心和面积
                if tissue_name in ['gallbladder', 'cystic_duct', 'hepatic_vein', 'liver']:
                    M = cv2.moments(mask)
                    if M["m00"] > 0:
                        geometry = {
                            'centroid': [float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"])],
                            'area_px': float(M["m00"])
                        }
                    else:
                        geometry = None
                else:
                    geometry = None
                
                tissues[tissue_name] = {
                    'visible': True,
                    'bbox': bbox,
                    'pixel_count': pixel_count,
                    'geometry': geometry
                }
            else:
                tissues[tissue_name] = {
                    'visible': False,
                    'bbox': None,
                    'pixel_count': 0
                }
        
        return tissues
    
    def _extract_vessels_fast(self, seg_pred: np.ndarray, frame_idx: int,
                             instrument_masks: Optional[np.ndarray]) -> Dict:
        """快速提取血管信息（简化几何计算）"""
        vessels = {}
        
        # ⚡ 简化几何计算：只计算重心和面积
        # IMA (class 1)
        ima_mask = (seg_pred == 1).astype(np.uint8)
        ima_visible = bool(ima_mask.sum() > 100)
        vessels['ima_visible'] = ima_visible
        vessels['ima_bbox'] = self._extract_bbox(ima_mask) if ima_visible else None
        if ima_visible:
            M = cv2.moments(ima_mask)
            vessels['ima_geometry'] = {'centroid': [M["m10"]/M["m00"], M["m01"]/M["m00"]], 'area_px': M["m00"]} if M["m00"] > 0 else None
        else:
            vessels['ima_geometry'] = None
        
        # IMV (class 2)
        imv_mask = (seg_pred == 2).astype(np.uint8)
        imv_visible = bool(imv_mask.sum() > 100)
        vessels['imv_visible'] = imv_visible
        vessels['imv_bbox'] = self._extract_bbox(imv_mask) if imv_visible else None
        if imv_visible:
            M = cv2.moments(imv_mask)
            vessels['imv_geometry'] = {'centroid': [M["m10"]/M["m00"], M["m01"]/M["m00"]], 'area_px': M["m00"]} if M["m00"] > 0 else None
        else:
            vessels['imv_geometry'] = None
        
        # Ureter (class 3)
        ureter_mask = (seg_pred == 3).astype(np.uint8)
        ureter_visible = bool(ureter_mask.sum() > 100)
        vessels['ureter_visible'] = ureter_visible
        vessels['ureter_bbox'] = self._extract_bbox(ureter_mask) if ureter_visible else None
        if ureter_visible:
            M = cv2.moments(ureter_mask)
            vessels['ureter_geometry'] = {'centroid': [M["m10"]/M["m00"], M["m01"]/M["m00"]], 'area_px': M["m00"]} if M["m00"] > 0 else None
        else:
            vessels['ureter_geometry'] = None
        
        # Hypogastric nerves (class 4, if exists)
        if seg_pred.max() >= 4:
            hypogastric_mask = (seg_pred == 4).astype(np.uint8)
            hypogastric_visible = bool(hypogastric_mask.sum() > 100)
            vessels['hypogastric_visible'] = hypogastric_visible
            vessels['hypogastric_bbox'] = self._extract_bbox(hypogastric_mask) if hypogastric_visible else None
        
        # Instrument positions
        if instrument_masks is not None and frame_idx < len(instrument_masks):
            frame_instruments = instrument_masks[frame_idx]
            if isinstance(frame_instruments, dict):
                for inst_id in [1, 2]:
                    if inst_id in frame_instruments:
                        mask = frame_instruments[inst_id].squeeze()
                        if mask.sum() > 0:
                            M = cv2.moments(mask.astype(np.uint8))
                            if M["m00"] > 0:
                                tip = [int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])]
                                if inst_id == 1:
                                    vessels['left_arm_tip'] = tip
                                else:
                                    vessels['right_arm_tip'] = tip
        
        return vessels
    
    def _detect_phase(self, frame_data: Dict, task: str) -> Tuple[str, float]:
        """简化的Phase检测（仅用于初始化，后续由 phase_analyzer 精细分析）"""
        if task == 'cholecystectomy':
            tissues = frame_data.get('tissues', {})
            
            # 优先级规则（由高到低）
            if tissues.get('specimen_bag', {}).get('visible'):
                return 'gallbladder_packaging', 0.9
            elif tissues.get('l_hook_electrocautery', {}).get('visible'):
                return 'gallbladder_dissection', 0.8
            elif tissues.get('cystic_duct', {}).get('visible'):
                return 'calot_triangle_dissection', 0.85
            elif tissues.get('grasper', {}).get('visible'):
                return 'preparation', 0.8
            else:
                # ⚡ 默认为 preparation（手术开始阶段，镜头调整/器械准备）
                # 而不是 unknown，避免视频开头被误标记
                return 'preparation', 0.6
        else:
            return 'surgical_phase', 0.7
    
    def _compute_global_stats(self, frames_data: List[Dict], task: str) -> Dict:
        """计算全局统计"""
        if not frames_data:
            return {'global_stats': {}}
        
        avg_clarity = np.mean([f.get('clarity_score', 0) for f in frames_data])
        
        if task == 'cholecystectomy':
            return {
                'global_stats': {
                    'avg_clarity': round(float(avg_clarity), 2),
                    'total_sampled_frames': len(frames_data)
                }
            }
        else:
            ima_visible = sum(1 for f in frames_data if f.get('ima_visible', False))
            imv_visible = sum(1 for f in frames_data if f.get('imv_visible', False))
            
            return {
                'global_stats': {
                    'avg_clarity': round(float(avg_clarity), 2),
                    'ima_visible_ratio': round(ima_visible / len(frames_data), 2),
                    'imv_visible_ratio': round(imv_visible / len(frames_data), 2),
                }
            }
    
    def _compute_sampled_frames(self, total_frames: int, fps: float, duration_s: float) -> List[int]:
        """计算采样帧索引"""
        sample_interval_frames = max(1, int(self.sampling_interval * fps))
        return list(range(0, total_frames, sample_interval_frames))

