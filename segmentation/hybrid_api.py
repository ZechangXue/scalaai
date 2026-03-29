"""
4类组织分割API - 使用single_split_best模型
支持4类组织识别和文字标注：Background, IMA, IMV, Ureter
"""
import os
import sys
from pathlib import Path
from typing import Dict, Optional
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2

# 训练时的配置参数（与Primo_AI_training/src/config.py一致）
IMAGE_HEIGHT = 512
IMAGE_WIDTH = 512
NORMALIZE_MEAN = [0.485, 0.456, 0.406]  # ImageNet mean
NORMALIZE_STD = [0.229, 0.224, 0.225]   # ImageNet std

# 创建简化版的模型类（不依赖PyTorch Lightning，仅用于推理）
# 基于DeepSurgVLLM-main的模型定义，但不依赖PyTorch Lightning
try:
    import segmentation_models_pytorch as smp
    
    class DeepSurgSegWeighted(torch.nn.Module):
        """
        带类别权重的分割模型（简化版，仅用于推理）
        基于DeepSurgVLLM-main的模型定义，但不依赖PyTorch Lightning
        """
        def __init__(
            self, 
            arch='FPN',
            encoder_name='efficientnet-b4',
            in_channels=3,
            out_classes=4,
            class_weights=None,
            learning_rate=2e-4
        ):
            super().__init__()
            
            self.arch = arch
            self.encoder_name = encoder_name
            self.in_channels = in_channels
            self.out_classes = out_classes
            self.learning_rate = learning_rate
            
            # 创建模型
            if arch == 'FPN':
                self.model = smp.FPN(
                    encoder_name=encoder_name,
                    encoder_weights='imagenet',
                    in_channels=in_channels,
                    classes=out_classes
                )
            elif arch == 'UnetPlusPlus':
                self.model = smp.UnetPlusPlus(
                    encoder_name=encoder_name,
                    encoder_weights='imagenet',
                    in_channels=in_channels,
                    classes=out_classes
                )
            elif arch == 'Unet':
                self.model = smp.Unet(
                    encoder_name=encoder_name,
                    encoder_weights='imagenet',
                    in_channels=in_channels,
                    classes=out_classes
                )
            else:
                raise ValueError(f"不支持的架构: {arch}")
            
            # 类别权重（推理时不需要，但保留以兼容checkpoint）
            if class_weights is not None:
                if isinstance(class_weights, list):
                    class_weights = torch.tensor(class_weights, dtype=torch.float32)
                self.class_weights = class_weights
            else:
                self.class_weights = torch.ones(out_classes, dtype=torch.float32)
        
        def forward(self, x):
            """
            前向传播
            
            Args:
                x: 输入tensor，应该是预处理后的 (B, C, H, W) 格式，已经归一化
            """
            # x 应该是已经预处理好的 [B, C, H, W] 格式，直接传入模型
            return self.model(x)
    
    MODEL_AVAILABLE = True
    print(f"[Hybrid API] Created simplified DeepSurgSegWeighted model (no PyTorch Lightning dependency)")
    
except ImportError as e:
    import traceback
    print(f"Error: Could not create model (missing dependency): {e}")
    print(f"Required: segmentation_models_pytorch")
    print(f"Traceback:")
    traceback.print_exc()
    MODEL_AVAILABLE = False
    DeepSurgSegWeighted = None
except Exception as e:
    import traceback
    print(f"Error: Unexpected error creating model: {e}")
    print(f"Traceback:")
    traceback.print_exc()
    MODEL_AVAILABLE = False
    DeepSurgSegWeighted = None

# 4类组织类别定义：Background, IMA, IMV, Ureter
CLASSES = ['Background', 'IMA', 'IMV', 'Ureter']

# 类别颜色映射（RGB格式）
# 0: Background(黑色), 1: IMA(红色), 2: IMV(绿色), 3: Ureter(蓝色)
PALETTE = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]

# 全局模型缓存
_global_model = None
_model_path = None
_model_device = None


def mask_to_color(mask):
    """将类别mask转换为彩色图像（RGB格式）"""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    
    for i in range(len(PALETTE)):
        color_mask[mask == i] = PALETTE[i]
    
    # 转换为BGR格式（OpenCV使用）
    color_mask_bgr = cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR)
    return color_mask_bgr


def add_text_annotations(image, mask, min_area=500):
    """
    在图像上添加文字标注
    
    Args:
        image: 原始图像 (BGR格式)
        mask: 类别mask (H, W)
        min_area: 最小区域面积阈值
    
    Returns:
        overlay: 添加了文字标注的图像
    """
    overlay = image.copy()
    
    for i, class_name in enumerate(CLASSES):
        if class_name == 'Background':
            continue
        
        class_mask = (mask == i).astype(np.uint8) * 255
        contours, _ = cv2.findContours(class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                x, y, w, h = cv2.boundingRect(contour)
                text_x = x + w // 2
                text_y = y + h // 2
                
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.4
                thickness = 1
                
                (text_width, text_height), _ = cv2.getTextSize(class_name, font, font_scale, thickness)
                
                # 绘制黑色背景框
                cv2.rectangle(overlay,
                            (text_x - text_width // 2 - 2, text_y - text_height // 2 - 2),
                            (text_x + text_width // 2 + 2, text_y + text_height // 2 + 2),
                            (0, 0, 0), -1)
                
                # 绘制白色文字
                cv2.putText(overlay, class_name,
                          (text_x - text_width // 2, text_y + text_height // 2),
                          font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    
    return overlay


def overlay_mask_on_image(image, color_mask, alpha=0.4):
    """将彩色mask半透明叠加到原图上"""
    return cv2.addWeighted(image, 1 - alpha, color_mask, alpha, 0)


def load_segmentation_model(
    checkpoint_path: Optional[str] = None,
    device: Optional[str] = None
):
    """
    加载4类分割模型（single_split_best模型）
    注意：此模型用于IMA/IMV/Ureter分割，只使用单个模型进行预测，不使用混合推理
    
    Args:
        checkpoint_path: 模型checkpoint路径（默认使用当前项目的single_split_best.pth）
        device: 设备 ('cuda'/'cpu'，None自动选择)
    
    Returns:
        (model, device): 加载的模型和设备
    """
    global _global_model, _model_path, _model_device
    
    if not MODEL_AVAILABLE or DeepSurgSegWeighted is None:
        raise ImportError("无法导入DeepSurgSegWeighted，请检查DeepSurgVLLM-main路径")
    
    # 设置默认路径（使用当前项目的checkpoint）
    if checkpoint_path is None:
        current_seg_path = Path(__file__).parent
        checkpoint_path = str(current_seg_path / 'checkpoints' / 'single_split_best.pth')
    
    # 设置默认设备
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    device_obj = torch.device(device)
    
    # 如果模型已加载且路径相同，直接返回
    if (_global_model is not None and 
        _model_path == checkpoint_path and 
        _model_device == device):
        print(f"[Segmentation] Using preloaded model from {checkpoint_path}")
        return _global_model, device_obj
    
    # 加载模型
    print(f"[Segmentation] Loading single_split_best model from {checkpoint_path} on {device}...")
    print(f"[Segmentation] Note: Using single model only (no hybrid inference, no post-processing)")
    
    # 创建模型（与训练时一致，4类分割：Background, IMA, IMV, Ureter）
    # 使用与训练时相同的方式创建模型
    model = smp.FPN(
        encoder_name="efficientnet-b4",
        encoder_weights=None,  # 不使用预训练权重，加载我们自己的
        in_channels=3,
        classes=4,
        activation=None  # 推理时手动做softmax
    )
    
    # 加载checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device_obj, weights_only=False)
    
    # 处理不同格式的checkpoint
    if 'state_dict' in checkpoint:
        # PyTorch Lightning checkpoint
        state_dict = checkpoint['state_dict']
        # 过滤掉不需要的键（如'std', 'mean'等统计信息）
        filtered_state_dict = {k: v for k, v in state_dict.items() if k not in ['std', 'mean']}
        model.load_state_dict(filtered_state_dict, strict=True)
    elif 'model_state_dict' in checkpoint:
        # 标准 PyTorch checkpoint（训练项目使用此格式）
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    else:
        model.load_state_dict(checkpoint, strict=True)
    
    model.to(device_obj)
    model.eval()
    
    # 缓存模型
    _global_model = model
    _model_path = checkpoint_path
    _model_device = device
    
    print(f"[Segmentation] Model loaded successfully! (4 classes: {', '.join(CLASSES)})")
    return model, device_obj


def predict_single_image(
    image_path: str,
    model=None,
    device=None,
    add_labels: bool = True,
    alpha: float = 0.4
) -> Dict:
    """
    预测单张图像（使用single_split_best模型，4类预测：Background, IMA, IMV, Ureter）
    
    Args:
        image_path: 图像路径或numpy数组 (BGR格式)
        model: 模型实例（如果为None，会加载默认模型）
        device: 设备（如果为None，会自动选择）
        add_labels: 是否添加文字标注
        alpha: mask叠加透明度
    
    Returns:
        Dict包含:
            - mask: 预测的类别mask (H, W)
            - overlay: 叠加了mask和标注的图像 (BGR)
            - color_mask: 彩色mask
    """
    if model is None:
        model, device = load_segmentation_model(device=device)
    
    # 读取图像
    if isinstance(image_path, str):
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
    else:
        # 假设是numpy数组
        image = image_path
    
    original_size = image.shape[:2]  # (H, W)
    
    # 预处理：转RGB（训练时使用RGB）
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 使用与训练时一致的预处理（albumentations）
    transform = A.Compose([
        A.Resize(IMAGE_HEIGHT, IMAGE_WIDTH, interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ToTensorV2(),
    ])
    
    # Apply transform (albumentations expects RGB numpy array)
    transformed = transform(image=image_rgb)
    image_tensor = transformed['image'].unsqueeze(0).to(device)  # [1, C, H, W]
    
    # 预测
    with torch.no_grad():
        logits = model.forward(image_tensor)
        prob_mask = logits.softmax(dim=1)
        pred_mask = prob_mask.argmax(dim=1)  # (1, H, W)
        
        # Resize回原始大小
        pred_mask = F.interpolate(
            pred_mask.unsqueeze(1).float(),
            size=original_size,
            mode='nearest'
        )
    
    pred_mask_np = pred_mask[0, 0].cpu().numpy().astype(np.uint8)
    
    # 生成彩色mask
    color_mask = mask_to_color(pred_mask_np)
    
    # 叠加到原图
    overlay = overlay_mask_on_image(image, color_mask, alpha=alpha)
    
    # 添加文字标注
    if add_labels:
        overlay = add_text_annotations(overlay, pred_mask_np)
    
    return {
        'mask': pred_mask_np,
        'overlay': overlay,
        'color_mask': color_mask
    }

