import os
import cv2
import torch
import numpy as np
import segmentation_models_pytorch as smp
import glob
from tqdm import tqdm

# Define the model class matching the original implementation
class DeepSurgSeg(torch.nn.Module):
    def __init__(self, arch, encoder_name, in_channels, out_classes, **kwargs):
        super().__init__()
        self.model = smp.create_model(
            arch, encoder_name=encoder_name, in_channels=in_channels, classes=out_classes, **kwargs
        )
        
        # Preprocessing parameters for image normalization
        params = smp.encoders.get_preprocessing_params(encoder_name)
        self.number_of_classes = out_classes
        self.register_buffer("std", torch.tensor(params["std"]))
        self.register_buffer("mean", torch.tensor(params["mean"]))

    def forward(self, image):
        # Normalize image (expects float tensor in range [0, 255])
        image = image.float()
        # Channel first: [B, H, W, C] -> [B, C, H, W]
        image = image.permute(0, 3, 1, 2)
        # Normalize with mean and std (reshape to [1, 3, 1, 1] for broadcasting)
        mean = self.mean.view(1, 3, 1, 1)
        std = self.std.view(1, 3, 1, 1)
        image = (image - mean) / std
        mask = self.model(image)
        return mask

# Constants
CLASSES = ['Black Background', 'Abdominal Wall', 'Liver', 'Gastrointestinal Tract', 'Fat', 'Grasper',
            'Connective Tissue', 'Blood', 'Cystic Duct', 'L-hook Electrocautery', 'Gallbladder',
            'Hepatic Vein', 'Liver Ligament']
PALETTE = [(0, 0, 0), (127, 127, 127), (210, 140, 140), (255, 114, 114), (231, 70, 156),
        (186, 183, 75), (170, 255, 0), (255, 85, 0), (255, 0, 0), (255, 255, 0),
        (169, 255, 184), (255, 160, 165), (0, 50, 128), (111, 74, 0)]

# Paths
CHECKPOINT_PATH = r"c:\job\DeepSurg\important\test\effb4_weighted-epoch=26-valid_dataset_iou=0.8024.ckpt"
TEST_DATA_DIR = r"c:\job\DeepSurg\important\test\testdata"
OUTPUT_DIR = r"c:\job\DeepSurg\important\test\output"

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load model
print("Loading model...")

# Initialize model structure - USE efficientnet-b4 instead of timm-efficientnet-b4
model = DeepSurgSeg(
    arch="FPN",
    encoder_name="efficientnet-b4",  # Changed from timm-efficientnet-b4
    in_channels=3,
    out_classes=len(CLASSES)
)

# Load weights manually from checkpoint
try:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    state_dict = checkpoint['state_dict']
    model.load_state_dict(state_dict, strict=False)
    print("Model loaded successfully using pure PyTorch.")
except Exception as e:
    print(f"Error loading model: {e}")
    raise e

model.to(device)
model.eval()

def predict_and_save(image_path):
    filename = os.path.basename(image_path)
    save_path = os.path.join(OUTPUT_DIR, filename)
    
    # Load and preprocess the image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read {image_path}")
        return

    # Convert to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize to model input size and convert to tensor
    # Keep as [H, W, C] format, model will handle permutation
    image_resized = torch.tensor(cv2.resize(image, (320, 320), interpolation=cv2.INTER_LINEAR)).to(device).unsqueeze(0)
    
    with torch.no_grad():
        logits = model.forward(image_resized)
        logits = logits.softmax(dim=1)
        logits = logits.argmax(dim=1)
        logits = torch.nn.functional.interpolate(logits.unsqueeze(1).float(), size=(image.shape[0], image.shape[1]), mode='nearest')

    # Converting to RGB
    logits = logits.cpu().numpy()
    colored_mask = np.zeros((logits.shape[2], logits.shape[3], 3), dtype=np.uint8)
    for i in range(len(CLASSES)):
        colored_mask[logits[0, 0] == i] = PALETTE[i]
    
    # Overlaying the mask on the original image
    overlay = cv2.addWeighted(image, 0.8, colored_mask, 0.2, 0)
    overlay = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    
    # Draw contours and labels
    for i, tissue in enumerate(CLASSES):
        if tissue == 'Black Background':
            continue
        
        mask = (logits[0, 0] == i).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) > 500:  # Filter small areas
                x, y, w, h = cv2.boundingRect(contour)
                cv2.putText(overlay, tissue, (x + w // 2, y + h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    cv2.imwrite(save_path, overlay)

# Run prediction
image_files = glob.glob(os.path.join(TEST_DATA_DIR, "*.png"))
print(f"Found {len(image_files)} images.")

for img_path in tqdm(image_files):
    predict_and_save(img_path)

print("Processing complete.")
