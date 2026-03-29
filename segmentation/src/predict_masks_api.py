"""
API wrapper for predict_masks.py prediction logic
Provides functions for webapp video segmentation integration (13-class model)
"""
import cv2
import torch
import numpy as np
import segmentation_models_pytorch as smp
from pathlib import Path


class DeepSurgSeg(torch.nn.Module):
    """13-class DeepSurgSeg wrapper (same as scala0)."""

    def __init__(self, arch, encoder_name, in_channels, out_classes, **kwargs):
        super().__init__()
        self.model = smp.create_model(
            arch, encoder_name=encoder_name, in_channels=in_channels, classes=out_classes, **kwargs
        )
        params = smp.encoders.get_preprocessing_params(encoder_name)
        self.number_of_classes = out_classes
        self.register_buffer("std", torch.tensor(params["std"]))
        self.register_buffer("mean", torch.tensor(params["mean"]))

    def forward(self, image):
        # image: [B, H, W, C] float
        image = image.float()
        image = image.permute(0, 3, 1, 2)
        mean = self.mean.view(1, 3, 1, 1)
        std = self.std.view(1, 3, 1, 1)
        image = (image - mean) / std
        return self.model(image)


# 13-class definitions (from scala0)
CLASSES = [
    'Black Background',      # 0
    'Abdominal Wall',        # 1
    'Liver',                 # 2
    'Gastrointestinal Tract',# 3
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

PALETTE = [
    (0, 0, 0),
    (127, 127, 127),
    (210, 140, 140),
    (255, 114, 114),
    (231, 70, 156),
    (186, 183, 75),
    (170, 255, 0),
    (255, 85, 0),
    (255, 0, 0),
    (255, 255, 0),
    (169, 255, 184),
    (255, 160, 165),
    (0, 50, 128),
    (111, 74, 0),
]

# Default checkpoint: reproduce_best 13-class ckpt in scalanew/segmentation/checkpoints
current_dir = Path(__file__).parent.parent
DEFAULT_CHECKPOINT_PATH = str(current_dir / 'checkpoints' / 'reproduce_best-epoch=76-valid_dataset_iou=0.9579.ckpt')


def load_model(checkpoint_path=None, device=None):
    """Load the 13-class DeepSurgSeg model."""
    if checkpoint_path is None:
        checkpoint_path = DEFAULT_CHECKPOINT_PATH

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"[predict_masks_api] Loading 13-class model from: {checkpoint_path}")
    print(f"[predict_masks_api] Using device: {device}")

    model = DeepSurgSeg(
        arch="FPN",
        encoder_name="efficientnet-b4",
        in_channels=3,
        out_classes=len(CLASSES)
    )

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        # DeepSurgSeg 本身带有 'model.' 前缀，state_dict 结构与之匹配，无需修改 key
        model.load_state_dict(state_dict, strict=False)
        print("[predict_masks_api] Model loaded successfully")
    except Exception as e:
        print(f"[predict_masks_api] Error loading model: {e}")
        raise e

    model.to(device)
    model.eval()
    return model, device


def predict_frame(image, model, device):
    """
    Predict 13-class segmentation for a single frame.
    Returns overlay, colored mask, and class id map (logits).
    """
    if isinstance(image, str):
        image = cv2.imread(image)
        if image is None:
            raise ValueError(f"Could not read image: {image}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize to 320x320 as in scala0, keep [H,W,C], model handles permutation & normalization
    image_resized = cv2.resize(image_rgb, (320, 320), interpolation=cv2.INTER_LINEAR)
    image_tensor = torch.tensor(image_resized).to(device).unsqueeze(0)  # [1,H,W,C]

    with torch.no_grad():
        logits = model.forward(image_tensor)
        logits = logits.softmax(dim=1)
        logits = logits.argmax(dim=1)
        logits = torch.nn.functional.interpolate(
            logits.unsqueeze(1).float(),
            size=(image.shape[0], image.shape[1]),
            mode='nearest'
        )

    logits_np = logits.cpu().numpy()
    class_map = logits_np[0, 0].astype(np.uint8)

    colored_mask = np.zeros((class_map.shape[0], class_map.shape[1], 3), dtype=np.uint8)
    for idx in range(len(CLASSES)):
        colored_mask[class_map == idx] = PALETTE[idx]

    overlay = cv2.addWeighted(image_rgb, 0.8, colored_mask, 0.2, 0)

    # Draw labels for non-background tissues
    for idx, tissue in enumerate(CLASSES):
        if tissue == 'Black Background':
            continue
        mask_binary = (class_map == idx).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) > 500:
                x, y, w, h = cv2.boundingRect(contour)
                cv2.putText(
                    overlay,
                    tissue,
                    (x + w // 2, y + h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),
                    2
                )

    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    colored_mask_bgr = cv2.cvtColor(colored_mask, cv2.COLOR_RGB2BGR)

    return {
        'overlay': overlay_bgr,
        'mask': colored_mask_bgr,
        'logits': class_map
    }


if __name__ == "__main__":
    print("predict_masks_api module loaded successfully (13-class)")
    print(f"Classes: {len(CLASSES)}")
    print(f"Default device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
