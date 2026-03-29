"""
Quick test script to visualize segmentation results of `single_split_best.pth`
on a given video.

用法（在项目根目录运行）:

    cd segmentation
    python test_single_split_video.py

默认:
- 使用检查点:  checkpoints/single_split_best.pth
- 使用视频:    video/Lap-Ar-3_IMA_segment2_10-20_to_10-35_fixed.mp4
- 输出视频:    demo_outputs/Lap-Ar-3_IMA_segment2_10-20_to_10-35_fixed_single_split_demo.mp4
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def add_src_to_path():
    """确保可以从 segmentation/src 导入模块"""
    base_dir = Path(__file__).parent
    src_dir = base_dir / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def load_model_from_checkpoint(checkpoint_path: Path, device: torch.device):
    """
    使用 train_new.py 中的配置和模型结构加载 single_split_best.pth
    """
    add_src_to_path()

    import config_new as config
    from train_new import create_model

    # 创建模型
    model = create_model(config).to(device)

    # 加载权重
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()

    print(f"[INFO] Loaded checkpoint: {checkpoint_path}")
    return model, config


def preprocess_frame(frame_bgr: np.ndarray, config) -> torch.Tensor:
    """
    将原始 BGR 帧预处理成模型输入:
    - BGR -> RGB
    - resize 到 config.IMAGE_HEIGHT / IMAGE_WIDTH
    - 归一化到 [0,1] 并按 ImageNet 均值方差标准化
    """
    image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(
        image_rgb,
        (config.IMAGE_WIDTH, config.IMAGE_HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )

    image = image_resized.astype(np.float32) / 255.0
    mean = np.array(config.NORMALIZE_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(config.NORMALIZE_STD, dtype=np.float32).reshape(1, 1, 3)
    image = (image - mean) / std

    # HWC -> CHW
    image = np.transpose(image, (2, 0, 1))
    tensor = torch.from_numpy(image).unsqueeze(0)  # [1,3,H,W]
    return tensor


def mask_to_color(mask: np.ndarray) -> np.ndarray:
    """
    将 0-5 的标签 mask 转成彩色 mask（BGR）
    约定:
    0: Background      -> 黑色
    1: IMA             -> 红色
    2: IMV             -> 绿色
    3: Ureter          -> 蓝色
    4: HypogastricNerves -> 黄色
    5: Instruments     -> 品红色
    """
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    palette = {
        0: (0, 0, 0),
        1: (0, 0, 255),
        2: (0, 255, 0),
        3: (255, 0, 0),
        4: (0, 255, 255),
        5: (255, 0, 255),
    }

    for cls_id, color in palette.items():
        if cls_id == 0:
            continue
        mask_cls = mask == cls_id
        color_mask[mask_cls] = color

    return color_mask


def overlay_mask_on_frame(frame_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    将彩色 mask 叠加到原始 BGR 帧上
    """
    color_mask = mask_to_color(mask)
    overlay = cv2.addWeighted(frame_bgr, 1 - alpha, color_mask, alpha, 0)
    return overlay


def process_video_with_model(
    video_path: Path,
    output_path: Path,
    model: torch.nn.Module,
    config,
    device: torch.device,
):
    """
    使用给定模型处理整个视频，生成带分割叠加的 demo 视频
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Video: {video_path.name}")
    print(f"       Resolution: {width}x{height}, FPS: {fps:.2f}, Frames: {total_frames}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps if fps > 0 else 10, (width, height))

    frame_idx = 0
    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            tensor = preprocess_frame(frame, config).to(device)
            logits = model(tensor)
            # [1,C,H,W] -> [H,W]
            pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)

            # resize mask back to original frame size
            mask_resized = cv2.resize(
                pred,
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )

            overlay = overlay_mask_on_frame(frame, mask_resized, alpha=0.5)
            writer.write(overlay)

            frame_idx += 1
            if frame_idx % 20 == 0:
                print(f"[INFO] Processed {frame_idx}/{total_frames} frames", end="\r")

    cap.release()
    writer.release()
    print(f"\n[INFO] Saved demo video to: {output_path}")


def main():
    base_dir = Path(__file__).parent

    # 默认使用的 checkpoint 和 video
    checkpoint_path = base_dir / "checkpoints" / "single_split_best.pth"
    video_path = base_dir / "video" / "Lap-AR5_segment_37-30_to_37-50_fixed.mp4"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    model, config = load_model_from_checkpoint(checkpoint_path, device)

    output_dir = base_dir / "demo_outputs"
    output_name = f"{video_path.stem}_single_split_demo.mp4"
    output_path = output_dir / output_name

    process_video_with_model(video_path, output_path, model, config, device)


if __name__ == "__main__":
    main()


