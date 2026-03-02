import torch
import torch.nn as nn
from torchvision.models import densenet121
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import json

# ======================
# CONFIG
# ======================
MODEL_PATH = "best_densenet_model.pth"
THRESHOLD_PATH = "optimal_thresholds.json"
NUM_CLASSES = 14

classes = [
    'Atelectasis','Cardiomegaly','Consolidation',
    'Edema','Effusion','Emphysema','Fibrosis',
    'Hernia','Infiltration','Mass','Nodule',
    'Pleural_Thickening','Pneumonia','Pneumothorax'
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ======================
# LOAD THRESHOLDS
# ======================
with open(THRESHOLD_PATH) as f:
    thresholds = json.load(f)

# ======================
# LOAD MODEL
# ======================
model = densenet121(weights=None)
model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# ======================
# TRANSFORM
# ======================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ======================
# LOAD TEST IMAGE
# ======================
image_path = "images/00000001_000.png"   # change to any image
image = Image.open(image_path).convert("RGB")

input_tensor = transform(image).unsqueeze(0).to(device)

# ======================
# PREDICTION
# ======================
with torch.no_grad():
    outputs = model(input_tensor)
    probs = torch.sigmoid(outputs).cpu().numpy()[0]

print("\nRaw Probabilities:\n")

for i, prob in enumerate(probs):
    print(f"{classes[i]} : {prob:.3f}")

print("\nCalibrated Predictions (Using Optimal Thresholds):\n")

for i, prob in enumerate(probs):
    class_name = classes[i]
    threshold = thresholds[class_name]

    if prob > threshold:
        print(f"{class_name} : {prob:.3f} (threshold={threshold:.3f})")