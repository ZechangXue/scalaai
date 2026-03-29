"""
Automatic Phase Detection Module
Analyzes video state data to automatically detect surgical phases
"""
import json
import math
from typing import List, Dict, Any, Optional
from pathlib import Path


class PhaseAnalyzer:
    """
    Automatically detects surgical phases based on structure visibility and shape changes
    """
    
    def __init__(self):
        # Detection parameters (STRICT thresholds for actual dissection/cutting)
        self.window_size = 5  # Continuous frames to check
        self.compactness_threshold = 50.0  # MUST be severe irregularity (cutting/tearing)
        self.variance_threshold = 20.0  # Shape change variance
        self.area_decrease_threshold = 0.15  # 15% area decrease = cutting detected
        
    def calculate_shape_metrics(self, geometry: Dict[str, Any]) -> Dict[str, float]:
        """Calculate shape irregularity metrics"""
        perimeter = geometry.get('perimeter_px', 0)
        area = geometry.get('area_px', 0)
        
        if area == 0 or perimeter == 0:
            return {
                'circularity': 1.0,
                'compactness': 0.0,
                'regularity_score': 1.0
            }
        
        # Circularity: 4π*area / perimeter^2 (1.0 = perfect circle, <1.0 = irregular)
        circularity = (4 * math.pi * area) / (perimeter ** 2)
        
        # Compactness: perimeter^2 / area (lower = more compact/regular)
        compactness = (perimeter ** 2) / area
        
        # Regularity score (0-1, higher = more regular)
        regularity_score = min(1.0, circularity * (50.0 / max(compactness, 1.0)))
        
        return {
            'circularity': circularity,
            'compactness': compactness,
            'regularity_score': regularity_score
        }
    
    def detect_new_structures(self, current_frame: Dict, previous_frames: List[Dict]) -> List[str]:
        """Detect newly visible structures (e.g., cystic_duct appearing)"""
        if not previous_frames:
            return []
        
        new_structures = []
        current_tissues = current_frame.get('tissues', {})
        
        # Key structures that indicate dissection progress
        key_structures = ['cystic_duct', 'hepatic_vein', 'connective_tissue']
        
        for structure in key_structures:
            # Check if visible in current frame
            if current_tissues.get(structure, {}).get('visible', False):
                # Check if it was NOT visible in previous frames
                was_visible_before = False
                for prev_frame in previous_frames[-self.window_size:]:
                    if prev_frame.get('tissues', {}).get(structure, {}).get('visible', False):
                        was_visible_before = True
                        break
                
                if not was_visible_before:
                    new_structures.append(structure)
        
        return new_structures
    
    def analyze_gallbladder_changes(self, frames: List[Dict], start_idx: int) -> Dict[str, Any]:
        """
        Analyze gallbladder shape changes - looking for DESTRUCTIVE changes (cutting, tearing)
        NOT just manipulation or traction
        """
        if start_idx < self.window_size - 1:
            return {
                'has_destructive_changes': False,
                'avg_compactness': 0.0,
                'variance': 0.0,
                'max_compactness': 0.0,
                'area_decrease_ratio': 0.0,
                'has_severe_irregularity': False
            }
        
        compactness_values = []
        regularity_values = []
        area_values = []
        
        for i in range(start_idx - self.window_size + 1, start_idx + 1):
            if i >= len(frames):
                break
                
            frame = frames[i]
            gb = frame.get('tissues', {}).get('gallbladder', {})
            
            if gb.get('visible', False) and 'geometry' in gb:
                metrics = self.calculate_shape_metrics(gb['geometry'])
                compactness_values.append(metrics['compactness'])
                regularity_values.append(metrics['regularity_score'])
                area_values.append(gb['geometry'].get('area_px', 0))
        
        if len(compactness_values) < self.window_size // 2:
            return {
                'has_destructive_changes': False,
                'avg_compactness': 0.0,
                'variance': 0.0,
                'max_compactness': 0.0,
                'area_decrease_ratio': 0.0,
                'has_severe_irregularity': False
            }
        
        avg_compactness = sum(compactness_values) / len(compactness_values)
        variance = sum((x - avg_compactness) ** 2 for x in compactness_values) / len(compactness_values)
        max_compactness = max(compactness_values)
        avg_regularity = sum(regularity_values) / len(regularity_values)
        
        # Calculate area decrease (sign of cutting/destruction)
        area_decrease_ratio = 0.0
        if len(area_values) >= 2:
            initial_area = area_values[0]
            current_area = area_values[-1]
            if initial_area > 0:
                area_decrease_ratio = (initial_area - current_area) / initial_area
        
        # Check for SEVERE irregularity (not just manipulation)
        has_severe_irregularity = (
            max_compactness > self.compactness_threshold * 1.5 or  # Extreme irregularity
            avg_regularity < 0.2  # Very low regularity
        )
        
        # STRICT detection: Must have DESTRUCTIVE changes, not just manipulation
        has_destructive_changes = (
            # Option 1: Area significantly decreased (tissue cut away)
            (area_decrease_ratio > self.area_decrease_threshold) or
            
            # Option 2: SEVERE shape irregularity (tearing/cutting) + instrument active
            (has_severe_irregularity and avg_compactness > self.compactness_threshold) or
            
            # Option 3: Extremely high compactness with high variance (cutting in progress)
            (max_compactness > 60.0 and variance > self.variance_threshold)
        )
        
        return {
            'has_destructive_changes': has_destructive_changes,
            'avg_compactness': avg_compactness,
            'variance': variance,
            'max_compactness': max_compactness,
            'avg_regularity': avg_regularity,
            'area_decrease_ratio': area_decrease_ratio,
            'has_severe_irregularity': has_severe_irregularity
        }
    
    def detect_instrument_activity(self, frame: Dict) -> bool:
        """Detect if instruments are actively in contact/manipulating"""
        grasper_info = frame.get('grasper_info', {})
        
        # Check if grasper is in contact and applying traction
        has_contact = grasper_info.get('contact', False)
        has_traction = frame.get('has_traction', False)
        
        # Check if multiple instruments present
        instruments = frame.get('instruments', {})
        active_instruments = sum(1 for inst in instruments.values() if inst.get('visible', False))
        
        return has_contact or has_traction or active_instruments > 1
    
    def analyze_phases(self, state_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main analysis function: detect phases for all frames
        Returns updated state_data with phase information
        """
        frames = state_data.get('frames', [])
        if not frames:
            return state_data
        
        print(f"[Phase Analyzer] Analyzing {len(frames)} frames...")
        
        # Track state
        current_phase = "preparation"
        dissection_started = False
        dissection_start_frame = None
        
        # 连续满足条件的帧数计数器（防止单帧误判）
        consecutive_dissection_frames = 0
        min_consecutive_frames = 3  # 至少连续 3 帧满足条件才触发切换
        
        # Analyze each frame
        for i, frame in enumerate(frames):
            # If already in dissection, stay there (one-way transition)
            if dissection_started:
                frame['phase'] = "CalotTriangleDissection"
                frame['phase_confidence'] = 0.95
                continue
            
            # Check if key structures are visible (Preparation phase)
            tissues = frame.get('tissues', {})
            has_gallbladder = tissues.get('gallbladder', {}).get('visible', False)
            has_liver = tissues.get('liver', {}).get('visible', False)
            
            if not has_gallbladder:
                # 胆囊不可见时，默认为 preparation（可能是镜头调整或手术早期阶段）
                frame['phase'] = "preparation"
                frame['phase_confidence'] = 0.6
                continue
            
            # Default to preparation
            frame['phase'] = "preparation"
            frame['phase_confidence'] = 0.8
            
            # Check for dissection indicators (only after window_size frames)
            if i >= self.window_size - 1:
                # 1. Analyze gallbladder DESTRUCTIVE changes (cutting, tearing, not just manipulation)
                gb_changes = self.analyze_gallbladder_changes(frames, i)
                
                # 2. Detect new structures appearing (strong indicator of dissection progress)
                new_structures = self.detect_new_structures(frame, frames[:i])
                
                # 3. Check if l_hook is present and active (cautery device = cutting tool)
                tissues = frame.get('tissues', {})
                has_lhook = tissues.get('l_hook_electrocautery', {}).get('visible', False)
                
                # Decision logic: Enter CalotTriangleDissection phase
                # MUST have DESTRUCTIVE evidence WITH L-hook (cautery device)
                reasons = []
                trigger_dissection = False
                
                # CRITICAL: L-hook must be present for cutting/cautery
                # Without L-hook, any changes are just manipulation, not dissection
                if not has_lhook:
                    # Skip detection if no L-hook - can't be cutting without cutting tool
                    pass
                else:
                    # Criterion 1: Sustained high compactness (persistent irregularity from cutting)
                    # NOT just momentary deformation from pulling
                    if gb_changes['avg_compactness'] > self.compactness_threshold and gb_changes['has_severe_irregularity']:
                        reasons.append(f"Sustained GB irregularity (avg compactness: {gb_changes['avg_compactness']:.1f}) with L-hook")
                        trigger_dissection = True
                    
                    # Criterion 2: Area decrease WITH high compactness (real cutting, not just view change)
                    if gb_changes['area_decrease_ratio'] > self.area_decrease_threshold and gb_changes['avg_compactness'] > 40:
                        reasons.append(f"GB area decreased {gb_changes['area_decrease_ratio']*100:.1f}% with L-hook active")
                        trigger_dissection = True
                    
                    # Criterion 3: Extreme shape destruction (compactness > 70)
                    if gb_changes['max_compactness'] > 70.0:
                        reasons.append(f"Extreme GB destruction (compactness: {gb_changes['max_compactness']:.1f}) with L-hook")
                        trigger_dissection = True
                
                # Criterion 4: New critical structures exposed (definitive dissection progress)
                if 'cystic_duct' in new_structures:
                    reasons.append(f"Cystic duct exposed")
                    trigger_dissection = True
                
                # 判断是否满足条件（但不立即触发）
                if trigger_dissection and len(reasons) > 0:
                    consecutive_dissection_frames += 1
                    
                    # 只有连续 N 帧都满足条件，才真正触发阶段切换（防止单帧误判）
                    if consecutive_dissection_frames >= min_consecutive_frames:
                        dissection_started = True
                        dissection_start_frame = i - (min_consecutive_frames - 1)  # 记录第一次满足的帧
                        frame['phase'] = "CalotTriangleDissection"
                        frame['phase_confidence'] = 0.92
                        frame['phase_change_reason'] = "; ".join(reasons)
                        
                        # 回溯标记之前连续满足条件的帧
                        for j in range(max(0, i - min_consecutive_frames + 1), i):
                            frames[j]['phase'] = "CalotTriangleDissection"
                            frames[j]['phase_confidence'] = 0.92
                        
                        print(f"[Phase Analyzer] DISSECTION detected at frame {dissection_start_frame} ({frames[dissection_start_frame].get('t', 0):.1f}s)")
                        print(f"[Phase Analyzer] Triggered after {consecutive_dissection_frames} consecutive frames meeting criteria")
                        print(f"[Phase Analyzer] Evidence: {'; '.join(reasons)}")
                        print(f"[Phase Analyzer] Metrics: compactness={gb_changes['max_compactness']:.1f}, area_decrease={gb_changes['area_decrease_ratio']*100:.1f}%")
                else:
                    # 如果不满足条件，重置计数器
                    consecutive_dissection_frames = 0
        
        # Add summary
        state_data['phase_analysis'] = {
            'total_frames': len(frames),
            'dissection_start_frame': dissection_start_frame,
            'dissection_start_time': frames[dissection_start_frame]['t'] if dissection_start_frame else None,
            'phases_detected': ['preparation', 'CalotTriangleDissection'] if dissection_started else ['preparation']
        }
        
        print(f"[Phase Analyzer] Analysis complete. Dissection started: {dissection_started}")
        
        return state_data


def strip_to_phase_timeline(state_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    去掉逐帧 CV 细节，仅保留阶段时间轴（供 VLM-only / 无需 CV 辅助 clip 时使用）。
    调用前应先对 state_data 执行 analyze_phases（含 tissues 的完整中间结果）。
    """
    vid = state_data.get('video_id') or state_data.get('video_name')
    frames_out: List[Dict[str, Any]] = []
    for f in state_data.get('frames', []):
        row: Dict[str, Any] = {
            'frame_idx': f.get('frame_idx'),
            't': f.get('t'),
            'phase': f.get('phase'),
            'phase_confidence': f.get('phase_confidence'),
        }
        if f.get('phase_change_reason'):
            row['phase_change_reason'] = f['phase_change_reason']
        frames_out.append(row)
    return {
        'video_id': vid,
        'video_name': state_data.get('video_name') or vid,
        'fps': state_data.get('fps'),
        'duration_s': state_data.get('duration_s'),
        'total_frames': state_data.get('total_frames'),
        'sampled_frames': state_data.get('sampled_frames'),
        'sampling_interval_s': state_data.get('sampling_interval_s'),
        'frame_width': state_data.get('frame_width'),
        'frame_height': state_data.get('frame_height'),
        'export_profile': 'phase_only',
        'cv_assist_export': False,
        'phase_analysis': state_data.get('phase_analysis'),
        'frames': frames_out,
    }


def analyze_video_phases(state_json_path: Path) -> Dict[str, Any]:
    """
    Convenience function to analyze a state.json file
    """
    with open(state_json_path, 'r', encoding='utf-8') as f:
        state_data = json.load(f)
    
    analyzer = PhaseAnalyzer()
    updated_state = analyzer.analyze_phases(state_data)
    
    # Save updated state
    with open(state_json_path, 'w', encoding='utf-8') as f:
        json.dump(updated_state, f, indent=2)
    
    return updated_state['phase_analysis']


if __name__ == "__main__":
    # Test with the sample file
    import sys
    if len(sys.argv) > 1:
        state_path = Path(sys.argv[1])
        if state_path.exists():
            print(f"Analyzing {state_path}...")
            summary = analyze_video_phases(state_path)
            print("\nPhase Analysis Summary:")
            print(json.dumps(summary, indent=2))
        else:
            print(f"File not found: {state_path}")
    else:
        print("Usage: python phase_analyzer.py <path_to_state.json>")
