"""
13类组织分割视频处理模块
使用effb4_weighted模型处理视频，支持13类组织识别和文字标注
"""
import shutil
import subprocess
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from tqdm import tqdm


def _remux_mp4_for_browser_inplace(path: Path, fps: float) -> bool:
    """
    OpenCV 在 Linux/ARM 上常回退到 mp4v，浏览器 <video> 可能无法解码。
    若系统有 ffmpeg，则原地替换为 H.264 + yuv420p + faststart，便于各浏览器播放。
    """
    if shutil.which("ffmpeg") is None:
        return False
    tmp = path.with_name(path.stem + ".__webtmp__.mp4")
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            "-movflags",
            "+faststart",
            "-an",
            str(tmp),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if r.stderr:
                print(f"[Video] ffmpeg remux failed for {path.name}: {r.stderr[:300]}")
            return False
        tmp.replace(path)
        return True
    except Exception as exc:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        print(f"[Video] ffmpeg remux exception for {path.name}: {exc}")
        return False

try:
    # Add src directory to path for importing predict_masks_api
    import sys
    from pathlib import Path
    src_dir = Path(__file__).parent / 'src'
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    
    from predict_masks_api import predict_frame, CLASSES, PALETTE
    PREDICT_API_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import predict_masks_api: {e}")
    PREDICT_API_AVAILABLE = False



def process_video_hybrid(
    input_video_path: str,
    output_video_path: str,
    model,
    device=None,
    fps: int = 1,
    save_sample_frames: bool = False,
    sample_frames_dir: Optional[str] = None,
):
    """
    使用13类分割模型处理视频
    
    Args:
        input_video_path: 输入视频路径
        output_video_path: 输出「带标注」demo 视频路径（例如 *_demo.mp4）
        model: 模型实例
        device: 设备
        fps: 目标帧率
        save_sample_frames: 是否保存样本帧目录：sample_frames 为叠加图（报告展示），
            同目录上级的 sample_frames_original 为原始帧（供 VLM/LLM 视觉分析）
        sample_frames_dir: 叠加样本帧目录（通常为 .../sample_frames）
        
    额外行为：
        同时在同一目录下生成「original」原始视频：
        - 如果 output_video_path 以 *_demo.mp4 结尾，则原始视频命名为 *_demo_original.mp4
        - 否则命名为 *_original.mp4
    """
    if not PREDICT_API_AVAILABLE:
        raise ImportError("predict_masks_api不可用")
    
    # 打开输入视频
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {input_video_path}")
    
    # 获取视频属性
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 计算帧间隔（用于降采样）
    frame_interval = max(1, int(original_fps / fps))
    
    # 创建输出路径
    output_path = Path(output_video_path)
    # 带标注 demo 视频：使用传入路径
    demo_video_path = output_path
    # 原始视频：根据约定命名
    if demo_video_path.name.endswith("_demo.mp4"):
        original_video_path = demo_video_path.with_name(
            demo_video_path.name.replace("_demo.mp4", "_demo_original.mp4")
        )
    else:
        original_video_path = demo_video_path.with_name(f"{demo_video_path.stem}_original.mp4")

    # 创建视频写入器（使用H.264编码，浏览器兼容性更好）
    # 尝试使用H.264编码，如果不支持则回退到mp4v
    fourcc = cv2.VideoWriter_fourcc(*"avc1")  # H.264编码
    out_demo = cv2.VideoWriter(str(demo_video_path), fourcc, fps, (width, height))
    out_original = cv2.VideoWriter(str(original_video_path), fourcc, fps, (width, height))
    
    # 检查视频写入器是否成功创建
    if not out_demo.isOpened() or not out_original.isOpened():
        print(f"[Warning] Failed to open video writer with 'avc1', trying 'mp4v'...")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_demo = cv2.VideoWriter(str(demo_video_path), fourcc, fps, (width, height))
        out_original = cv2.VideoWriter(str(original_video_path), fourcc, fps, (width, height))
        if not out_demo.isOpened() or not out_original.isOpened():
            raise RuntimeError(f"Failed to create video writers for {demo_video_path} / {original_video_path}")
    
    # 创建样本帧目录：叠加（报告/UI）与原始（VLM 分析）同名文件对齐
    sample_frames_original_dir = None
    if save_sample_frames and sample_frames_dir:
        Path(sample_frames_dir).mkdir(parents=True, exist_ok=True)
        sample_frames_original_dir = Path(sample_frames_dir).parent / "sample_frames_original"
        sample_frames_original_dir.mkdir(parents=True, exist_ok=True)
    
    frame_count = 0
    processed_count = 0
    
    # 用于保存预测结果（供LLM模块使用）
    predictions_data = {}
    
    print(f"处理视频: {input_video_path}")
    print(f"  原始FPS: {original_fps:.2f}, 目标FPS: {fps}")
    print(f"  分辨率: {width}x{height}")
    print(f"  总帧数: {total_frames}, 帧间隔: {frame_interval}")
    
    with tqdm(total=total_frames, desc="处理视频") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 每隔frame_interval帧处理一次
            if frame_count % frame_interval == 0:
                # 使用predict_frame预测（传入numpy数组）
                result = predict_frame(
                    image=frame,  # 传入numpy数组 (BGR format)
                    model=model,
                    device=device
                )
                
                overlay = result['overlay']
                mask_logits = result['logits']  # Raw prediction logits for saving
                
                # 保存预测结果（使用原始帧索引作为key）
                predictions_data[frame_count] = mask_logits
                
                # 写入输出视频：带标注 + 原始
                out_demo.write(overlay)
                out_original.write(frame)
                
                # 保存样本帧：叠加（报告）+ 原始（视觉模型）
                if save_sample_frames and sample_frames_dir:
                    fname = f"frame_{processed_count:06d}.jpg"
                    frame_path = Path(sample_frames_dir) / fname
                    cv2.imwrite(str(frame_path), overlay)
                    if sample_frames_original_dir is not None:
                        cv2.imwrite(str(sample_frames_original_dir / fname), frame)
                
                processed_count += 1
            
            frame_count += 1
            pbar.update(1)
    
    cap.release()
    out_demo.release()
    out_original.release()
    
    # 确保视频文件已完全写入并关闭
    import time
    time.sleep(0.1)  # 等待文件系统同步
    
    # 验证视频文件是否成功创建（demo + original）
    for path in [demo_video_path, original_video_path]:
        if not path.exists():
            raise RuntimeError(f"Output video file was not created: {path}")
        video_size = path.stat().st_size
        if video_size == 0:
            raise RuntimeError(f"Output video file is empty: {path}")
        # 验证视频文件是否可以打开
        test_cap = cv2.VideoCapture(str(path))
        if not test_cap.isOpened():
            raise RuntimeError(f"Output video file cannot be opened: {path}")
        test_cap.release()

    # 浏览器兼容：mp4v/avc1 软解产物在部分环境下无法在 <video> 中解码，转 H.264
    remuxed = 0
    for path in [demo_video_path, original_video_path]:
        if _remux_mp4_for_browser_inplace(path, float(fps)):
            remuxed += 1
    if remuxed:
        print(f"   Web 兼容转码(H.264/libx264): {remuxed} 个文件")
    elif shutil.which("ffmpeg") is None:
        print(
            "   [提示] 未检测到 ffmpeg：若网页「视频加载失败」，请安装 ffmpeg 后重新跑分割。"
        )
    
    # 保存预测结果到npz文件（供LLM模块使用）
    output_dir = demo_video_path.parent
    predictions_dir = output_dir / 'vessel_predictions'
    predictions_dir.mkdir(parents=True, exist_ok=True)
    predictions_file = predictions_dir / "predictions.npz"
    
    # 导入13类组织定义
    try:
        from predict_masks_api import CLASSES
    except ImportError:
        CLASSES = ['Black Background', 'Abdominal Wall', 'Liver', 'Gastrointestinal Tract', 'Fat', 'Grasper',
                   'Connective Tissue', 'Blood', 'Cystic Duct', 'L-hook Electrocautery', 'Gallbladder',
                   'Hepatic Vein', 'Liver Ligament']
    
    np.savez_compressed(
        str(predictions_file),
        predictions=predictions_data,
        fps=original_fps,
        total_frames=total_frames,
        processed_frames=processed_count,
        frame_interval=frame_interval,
    )
    
    print(f"✅ 视频处理完成: {processed_count} 帧已处理")
    print(f"   输出 demo: {demo_video_path}")
    print(f"   输出 original: {original_video_path}")
    print(f"   预测结果已保存: {predictions_file}")

