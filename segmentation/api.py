"""
Segmentation API - 为 Web 应用提供分割功能接口
使用 DeepSurgVLLM 的 13-class 混合分割模型，提供丰富的组织/器械语义信息，
供 WebApp 和 LLM 导出 JSON state 使用。

本文件在逻辑上继承 scala0 中的 13-class pipeline，但保留 scalanew 的
全局模型缓存机制与对 WebApp 的输出约定：
- 视频分割输出（带标注）：segmentation/demo_outputs/{video_name}_demo.mp4
- 同目录生成原始视频：segmentation/demo_outputs/{video_name}_demo_original.mp4
- 可选样本帧：segmentation/demo_outputs/sample_frames/*（叠加）与 sample_frames_original/*（原帧，供 VLM）
- 不再生成 masks_data/*.npz（/masks 接口已移除）
"""
import os
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional
import glob

import cv2
import numpy as np
import torch
from tqdm import tqdm

# 导入predict_masks_api
try:
    # 确保当前目录在sys.path中（用于导入同目录下的模块）
    current_dir = Path(__file__).parent
    src_dir = current_dir / 'src'
    current_dir_str = str(current_dir)
    src_dir_str = str(src_dir)
    
    if current_dir_str not in sys.path:
        sys.path.insert(0, current_dir_str)
    if src_dir_str not in sys.path:
        sys.path.insert(0, src_dir_str)
    
    # 尝试导入
    import importlib.util
    predict_api_path = src_dir / 'predict_masks_api.py'
    if predict_api_path.exists():
        spec = importlib.util.spec_from_file_location("predict_masks_api", predict_api_path)
        predict_api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(predict_api)
        
        # 从模块中提取需要的函数和变量
        load_model_api = predict_api.load_model
        predict_frame = predict_api.predict_frame
        CLASSES = predict_api.CLASSES
        PALETTE = predict_api.PALETTE
        
        # 检查关键函数是否可用
        if load_model_api is None or predict_frame is None:
            raise ImportError("predict_masks_api loaded but key functions are None")
        PREDICT_API_AVAILABLE = True
        print("[Segmentation API] predict_masks_api loaded successfully (effb4_weighted model)")
    else:
        raise ImportError(f"predict_masks_api.py not found at {predict_api_path}")
        
except ImportError as e:
    import traceback
    print(f"Warning: Could not import predict_masks_api: {e}")
    print(f"Current directory: {Path(__file__).parent}")
    print(f"predict_masks_api.py exists: {(Path(__file__).parent / 'src' / 'predict_masks_api.py').exists()}")
    print(f"Traceback:")
    traceback.print_exc()
    PREDICT_API_AVAILABLE = False
    # 设置默认值以避免后续错误
    load_model_api = None
    predict_frame = None
    CLASSES = []
    PALETTE = []
except Exception as e:
    import traceback
    print(f"Warning: Error importing predict_masks_api: {e}")
    print(f"Traceback:")
    traceback.print_exc()
    PREDICT_API_AVAILABLE = False
    # 设置默认值以避免后续错误
    load_model_api = None
    predict_frame = None
    CLASSES = []
    PALETTE = []


# 全局模型缓存（用于预加载，避免重复加载权重）
_global_hybrid_model = None


def load_segmentation_model(checkpoint_path: Optional[str] = None, device: Optional[str] = None):
    """
    加载分割模型（13-class hybrid 模型），并使用全局缓存避免重复加载。

    Args:
        checkpoint_path: 模型权重路径（可选）。
            - 如果为 None，则按以下优先级选择：
              1) segmentation/checkpoints/crosscases.ckpt
              2) segmentation/checkpoints/reproduce_best-epoch=76-valid_dataset_iou=0.9579.ckpt
              3) predict_masks_api 中的默认权重
        device: 设备 (cuda/cpu)，默认自动检测

    Returns:
        (model, device): 加载的模型和设备元组
    """
    global _global_hybrid_model
    
    if not PREDICT_API_AVAILABLE:
        raise ImportError("predict_masks_api不可用，请检查predict_masks_api.py文件")
    
    # ⚡ 性能优化：如果模型已缓存，直接返回，避免重复加载
    if _global_hybrid_model is not None:
        print("[Segmentation API] ⚡ 使用已缓存的13-class模型（避免重复加载）")
        return _global_hybrid_model

    # 如果未显式传入 checkpoint_path，优先使用 reproduce_best ckpt
    if checkpoint_path is None:
        checkpoints_dir = Path(__file__).parent / "checkpoints"
        # 用户指定使用 reproduce_best-epoch=76-valid_dataset_iou=0.9579.ckpt
        reproduce_ckpt = checkpoints_dir / "reproduce_best-epoch=76-valid_dataset_iou=0.9579.ckpt"
        if reproduce_ckpt.exists():
            checkpoint_path = str(reproduce_ckpt)
            print(f"[Segmentation API] 使用 reproduce_best ckpt: {checkpoint_path}")
        else:
            print("[Segmentation API] reproduce_best ckpt 未找到，回退到 predict_masks_api 默认权重")

    # 首次加载模型（返回(model, device)元组）
    print("[Segmentation API] 首次加载13-class模型...")
    model, device_obj = load_model_api(
        checkpoint_path=checkpoint_path,
        device=device
    )

    # 缓存模型（用于后续使用）
    _global_hybrid_model = (model, device_obj)

    return model, device_obj


def run_video_segmentation(
    video_path: str,
    output_dir: str,
    checkpoint_path: Optional[str] = None,
    fps: int = 1,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    save_sample_frames: bool = False,
    use_preloaded_model: bool = True
) -> Dict[str, any]:
    """
    运行视频分割（13-class 模型），供 WebApp 与 LLM 使用。

    Args:
        video_path: 输入视频路径
        output_dir: 输出目录（通常为 segmentation/demo_outputs）
        checkpoint_path: 模型权重路径（默认使用 reproduce_best 或 predict_masks_api 默认权重）
        fps: 输出 demo 视频帧率
        device: 设备 (cuda/cpu)
        save_sample_frames: 是否在 output_dir/sample_frames 下保存样本帧
        use_preloaded_model: 是否使用预加载的模型（当前总是使用全局缓存）

    Returns:
        Dict 包含:
            - success: bool
            - output_video: str (输出 demo 视频路径)
            - predictions_file: Optional[str] (预测数据文件，留作兼容字段，目前为 None)
            - sample_frames_dir: Optional[str] (样本帧目录)
            - video_name: str (用于 LLM JSON state 导出的基础名，一般为 {stem}_demo)
            - error: Optional[str]
    """
    try:
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成输出视频名称（与 scala0 风格保持一致）
        video_name = Path(video_path).stem
        output_video = os.path.join(output_dir, f"{video_name}_demo.mp4")
        
        # 使用 predict_masks_api + hybrid_video_processor 处理视频
        if not PREDICT_API_AVAILABLE:
            return {
                'success': False,
                'error': "predict_masks_api不可用，请检查predict_masks_api.py文件"
            }
        
        try:
            # 加载（或复用缓存的）13-class 模型
            model = load_segmentation_model(checkpoint_path, device)

            # 准备样本帧目录
            sample_frames_dir = None
            if save_sample_frames:
                sample_frames_dir = os.path.join(output_dir, 'sample_frames')
            
            # 导入视频处理函数（与 scala0 中保持一致）
            from hybrid_video_processor import process_video_hybrid

            # 处理视频：仅生成叠加 mask 的 demo 视频与可选 sample_frames
            print(f"[Segmentation] Processing video with 13-class model: {video_path}")
            model_instance, device_obj = model  # model 是 (model, device) 元组
            process_video_hybrid(
                input_video_path=video_path,
                output_video_path=output_video,
                model=model_instance,
                device=device_obj,
                fps=fps,
                save_sample_frames=save_sample_frames,
                sample_frames_dir=sample_frames_dir
            )
            
        except Exception as e:
            import traceback
            return {
                'success': False,
                'error': f"Video segmentation failed: {str(e)}\n{traceback.format_exc()}"
            }
        
        # 查找样本帧目录（供 LLM 与调试使用）
        sample_frames_dir = None
        if save_sample_frames:
            sample_dir = os.path.join(output_dir, 'sample_frames')
            if os.path.exists(sample_dir):
                sample_frames_dir = sample_dir
        
        # predictions_file 当前不再单独使用（13-class 信息主要通过 predictions.npz 提供给 LLM 导出器）
        predictions_file = None
        
        return {
            'success': True,
            'output_video': output_video,
            'predictions_file': predictions_file,
            'sample_frames_dir': sample_frames_dir,
            'video_name': f"{video_name}_demo"
        }
        
    except Exception as e:
        import traceback
        return {
            'success': False,
            'error': f"{str(e)}\n{traceback.format_exc()}"
        }


def run_image_segmentation(
    image_path: str,
    output_dir: str,
    checkpoint_path: Optional[str] = None,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    save_masks: bool = True,
    save_overlays: bool = True
) -> Dict[str, any]:
    """
    运行单张图像分割（使用5类模型，支持组织识别和文字标注：Background, IMA, IMV, Ureter, HypogastricNerves）
    
    Args:
        image_path: 输入图像路径
        output_dir: 输出目录
        checkpoint_path: 主模型权重路径（可选）
        device: 设备
        save_masks: 是否保存掩码
        save_overlays: 是否保存叠加图（包含文字标注）
    
    Returns:
        Dict 包含:
            - success: bool
            - mask_image: Optional[str]
            - overlay_image: Optional[str] (包含文字标注)
            - error: Optional[str]
    """
    try:
        if not PREDICT_API_AVAILABLE:
            return {
                'success': False,
                'error': "predict_masks_api不可用，请检查predict_masks_api.py文件"
            }
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'masks'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'overlays'), exist_ok=True)
        
        # 加载模型
        model, device_obj = load_segmentation_model(checkpoint_path, device)
        
        # 预测图像
        print(f"[Segmentation] Processing image: {image_path}")
        result = predict_frame(
            image=image_path,
            model=model,
            device=device_obj
        )
        
        # 保存结果
        image_name = Path(image_path).stem
        mask_image = None
        overlay_image = None
        
        if save_masks:
            mask_path = os.path.join(output_dir, 'masks', f"{image_name}.png")
            cv2.imwrite(mask_path, result['mask'])
            mask_image = mask_path
        
        if save_overlays:
            overlay_path = os.path.join(output_dir, 'overlays', f"{image_name}.png")
            cv2.imwrite(overlay_path, result['overlay'])
            overlay_image = overlay_path
        
        return {
            'success': True,
            'mask_image': mask_image,
            'overlay_image': overlay_image,
            'original_image': image_path
        }
        
    except Exception as e:
        import traceback
        return {
            'success': False,
            'error': f"{str(e)}\n{traceback.format_exc()}"
        }


if __name__ == "__main__":
    # 测试代码
    print("Segmentation API module loaded successfully")
    print(f"Default device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

