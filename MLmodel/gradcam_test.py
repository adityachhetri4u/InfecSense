import torch
import torch.nn as nn
from torchvision.models import densenet121
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import cv2
import numpy as np

from gradcam import GradCAM

MODEL_PATH = "best_densenet_model.pth"
NUM_CLASSES = 14

classes = ['Atelectasis','Cardiomegaly','Consolidation',
           'Edema','Effusion','Emphysema','Fibrosis',
           'Hernia','Infiltration','Mass','Nodule',
           'Pleural_Thickening','Pneumonia','Pneumothorax']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = densenet121(weights=None)
model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# Target last conv layer

gradcam = GradCAM(model)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

image_path = "images/00000001_000.png"
image = Image.open(image_path).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(device)

# Choose class index (example: Cardiomegaly = 1)
class_index = 1

cam = gradcam.generate(input_tensor, class_index)

# Overlay heatmap
image_np = np.array(image.resize((224,224)))
heatmap = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
overlay = heatmap * 0.4 + image_np

plt.figure(figsize=(6,6))
plt.imshow(overlay.astype(np.uint8))
plt.title(f"Grad-CAM: {classes[class_index]}")
plt.axis("off")
plt.show()