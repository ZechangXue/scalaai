"""
生成对比可视化图片
从data/images中随机选取200张图片，生成包含三部分的可视化：
- 左：原始图片
- 中：Ground Truth在原始图片上的叠加
- 右：模型预测在原始图片上的叠加
"""
import os
import random
import glob
import torch
import cv2
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

# 导入项目模块
import sys
sys.path.append('src')
import config
from model import create_model


def set_random_seed(seed=42):
    """设置随机种子以保证可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def load_model(checkpoint_path, device):
    """
    加载训练好的模型
    
    Args:
        checkpoint_path: 模型权重文件路径
        device: 设备
    
    Returns:
        model: 加载好的模型
    """
    print(f"正在加载模型: {checkpoint_path}...")
    
    # 创建模型
    model = create_model(config)
    model = model.to(device)
    
    # 加载权重
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    print("模型加载成功！")
    
    return model


def get_all_images():
    """
    获取所有图片文件路径
    
    Returns:
        image_files: 图片路径列表
    """
    image_dir = "data/images"
    extensions = ['*.png', '*.jpg', '*.jpeg']
    image_files = []
    
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(image_dir, ext)))
    
    # Windows系统可能会有重复，去重
    image_files = list(set(image_files))
    image_files.sort()
    
    return image_files


def load_image(image_path):
    """
    读取图片
    
    Args:
        image_path: 图片路径
    
    Returns:
        image_rgb: RGB格式的图片
        image_bgr: BGR格式的图片（用于OpenCV可视化）
    """
    pil_image = Image.open(image_path).convert('RGB')
    image_rgb = np.array(pil_image)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    
    return image_rgb, image_bgr


def load_mask(mask_path):
    """
    读取mask
    
    Args:
        mask_path: mask路径
    
    Returns:
        mask: 单通道mask (H, W)，值为类别索引
    """
    # 读取mask（彩色或灰度）
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if mask is None:
        raise ValueError(f"无法读取mask: {mask_path}")
    
    # 确保mask值在[0, NUM_CLASSES-1]范围内
    mask = np.clip(mask, 0, config.NUM_CLASSES - 1)
    
    return mask


def preprocess_for_model(image_rgb):
    """
    预处理图片用于模型推理
    
    Args:
        image_rgb: RGB格式的图片
    
    Returns:
        image_tensor: 预处理后的tensor
    """
    transform = A.Compose([
        A.Resize(config.IMAGE_HEIGHT, config.IMAGE_WIDTH),
        A.Normalize(mean=config.NORMALIZE_MEAN, std=config.NORMALIZE_STD),
        ToTensorV2(),
    ])
    
    transformed = transform(image=image_rgb)
    image_tensor = transformed['image'].unsqueeze(0)  # 添加batch维度
    
    return image_tensor


def predict(model, image_tensor, device):
    """
    使用模型进行预测
    
    Args:
        model: 模型
        image_tensor: 图片tensor
        device: 设备
    
    Returns:
        prediction: 预测的mask (H, W)
    """
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        prediction = torch.argmax(outputs, dim=1)
    
    return prediction.cpu().numpy()[0]


def create_colored_mask(mask):
    """
    将mask转换为彩色mask
    
    Args:
        mask: 单通道mask (H, W)
    
    Returns:
        colored_mask: 彩色mask (H, W, 3)
    """
    # 定义颜色映射（与训练时一致）
    colors = np.array([
        [0, 0, 0],       # Background - 黑色
        [255, 0, 0],     # IMA - 红色
        [0, 0, 255],     # IMV - 蓝色
    ], dtype=np.uint8)
    
    colored_mask = colors[mask]
    
    return colored_mask


def create_overlay(image_bgr, colored_mask, alpha=0.4):
    """
    创建叠加图像
    
    Args:
        image_bgr: 原始图片 (BGR格式)
        colored_mask: 彩色mask
        alpha: mask的透明度
    
    Returns:
        overlay: 叠加后的图像
    """
    # 确保尺寸一致
    if image_bgr.shape[:2] != colored_mask.shape[:2]:
        colored_mask = cv2.resize(colored_mask, (image_bgr.shape[1], image_bgr.shape[0]))
    
    overlay = cv2.addWeighted(image_bgr, 1 - alpha, colored_mask, alpha, 0)
    
    return overlay


def create_comparison_visualization(original_image, gt_overlay, pred_overlay):
    """
    创建三栏对比可视化
    
    Args:
        original_image: 原始图片
        gt_overlay: Ground Truth叠加图
        pred_overlay: 预测叠加图
    
    Returns:
        vis_image: 可视化图片
    """
    h, w = original_image.shape[:2]
    
    # 创建白色画布（三张图 + 两个间隔）
    gap = 20
    vis_image = np.ones((h + 60, w * 3 + gap * 2, 3), dtype=np.uint8) * 255
    
    # 放置三张图片
    vis_image[60:, :w] = original_image
    vis_image[60:, w+gap:w*2+gap] = gt_overlay
    vis_image[60:, w*2+gap*2:] = pred_overlay
    
    # 添加文字标签
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    font_thickness = 2
    text_color = (0, 0, 0)
    
    cv2.putText(vis_image, 'Original', (w//2 - 70, 40), font, font_scale, text_color, font_thickness)
    cv2.putText(vis_image, 'Ground Truth', (w + gap + w//2 - 120, 40), font, font_scale, text_color, font_thickness)
    cv2.putText(vis_image, 'Prediction', (w*2 + gap*2 + w//2 - 100, 40), font, font_scale, text_color, font_thickness)
    
    return vis_image


def process_images(image_files, model, device, output_dir, num_samples=200):
    """
    批量处理图片
    
    Args:
        image_files: 图片路径列表
        model: 模型
        device: 设备
        output_dir: 输出目录
        num_samples: 要处理的图片数量
    """
    mask_dir = "data/masks"
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n开始处理 {num_samples} 张图片...")
    
    success_count = 0
    failed_count = 0
    
    for image_path in tqdm(image_files[:num_samples], desc="生成可视化"):
        try:
            # 获取图片名称
            image_name = os.path.basename(image_path)
            name_without_ext = os.path.splitext(image_name)[0]
            
            # 构建mask路径
            mask_path = os.path.join(mask_dir, image_name)
            
            # 检查mask是否存在
            if not os.path.exists(mask_path):
                print(f"\n警告: 找不到对应的mask: {mask_path}")
                failed_count += 1
                continue
            
            # 读取图片和mask
            image_rgb, image_bgr = load_image(image_path)
            gt_mask = load_mask(mask_path)
            
            # 调整大小到模型输入尺寸
            image_bgr_resized = cv2.resize(image_bgr, (config.IMAGE_WIDTH, config.IMAGE_HEIGHT))
            gt_mask_resized = cv2.resize(gt_mask, (config.IMAGE_WIDTH, config.IMAGE_HEIGHT), 
                                        interpolation=cv2.INTER_NEAREST)
            
            # 模型预测
            image_tensor = preprocess_for_model(image_rgb)
            pred_mask = predict(model, image_tensor, device)
            
            # 创建彩色mask
            gt_colored = create_colored_mask(gt_mask_resized)
            pred_colored = create_colored_mask(pred_mask)
            
            # 创建叠加图
            gt_overlay = create_overlay(image_bgr_resized, gt_colored, alpha=0.4)
            pred_overlay = create_overlay(image_bgr_resized, pred_colored, alpha=0.4)
            
            # 创建三栏对比可视化
            vis_image = create_comparison_visualization(
                image_bgr_resized,
                gt_overlay,
                pred_overlay
            )
            
            # 保存结果
            output_path = os.path.join(output_dir, f"{name_without_ext}_comparison.png")
            cv2.imwrite(output_path, vis_image)
            
            success_count += 1
            
        except Exception as e:
            print(f"\n处理失败 {image_name}: {e}")
            failed_count += 1
            continue
    
    print("\n" + "="*80)
    print("处理完成！")
    print("="*80)
    print(f"成功: {success_count} 张")
    print(f"失败: {failed_count} 张")
    print(f"输出目录: {output_dir}")
    print("="*80)


def main():
    """主函数"""
    # 设置随机种子
    set_random_seed(42)
    
    # 配置参数
    checkpoint_path = "checkpoints/fold1_epoch_29_best.pth"
    output_dir = "comparison_visualizations"
    num_samples = 200
    
    # 设备
    device = config.DEVICE
    print(f"使用设备: {device}")
    
    # 加载模型
    model = load_model(checkpoint_path, device)
    
    # 获取所有图片
    print("\n扫描图片文件...")
    image_files = get_all_images()
    print(f"找到 {len(image_files)} 张图片")
    
    # 检查是否有足够的图片
    if len(image_files) < num_samples:
        print(f"警告: 图片数量 ({len(image_files)}) 少于请求数量 ({num_samples})")
        num_samples = len(image_files)
    
    # 随机选择图片
    print(f"\n随机选择 {num_samples} 张图片...")
    selected_images = random.sample(image_files, num_samples)
    
    # 处理图片
    process_images(selected_images, model, device, output_dir, num_samples)


if __name__ == "__main__":
    main()


