import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import densenet121
from sklearn.metrics import roc_curve
import torchvision.transforms as transforms
from PIL import Image
import os

from train_multilabel import ChestDataset  # reuse dataset class

# CONFIG
MODEL_PATH = "best_densenet_model.pth"
CSV_PATH = "Data_Entry_2017_v2020.csv"
IMAGE_DIR = "images"
NUM_CLASSES = 14
BATCH_SIZE = 12

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset same as training
df = pd.read_csv(CSV_PATH)
df = df[df["Finding Labels"] != "No Finding"]
df["Finding Labels"] = df["Finding Labels"].apply(lambda x: x.split("|"))

from sklearn.preprocessing import MultiLabelBinarizer
mlb = MultiLabelBinarizer()
labels = mlb.fit_transform(df["Finding Labels"])

from sklearn.model_selection import train_test_split
_, val_df, _, val_labels = train_test_split(
    df, labels, test_size=0.2, random_state=42
)

val_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

val_dataset = ChestDataset(val_df, val_labels, IMAGE_DIR, val_transform)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# Load model
model = densenet121(weights=None)
model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

all_preds = []
all_targets = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        outputs = model(images)
        probs = torch.sigmoid(outputs).cpu().numpy()

        all_preds.append(probs)
        all_targets.append(labels.numpy())

all_preds = np.vstack(all_preds)
all_targets = np.vstack(all_targets)

print("\nOptimal Thresholds Per Class:\n")

thresholds = {}

for i in range(NUM_CLASSES):
    fpr, tpr, thresh = roc_curve(all_targets[:, i], all_preds[:, i])

    # Youden’s J statistic
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_thresh = thresh[best_idx]

    thresholds[mlb.classes_[i]] = float(best_thresh)

    print(f"{mlb.classes_[i]} : {best_thresh:.3f}")

best_thresh = max(0.1, min(0.9, best_thresh))
# Save thresholds
import json
with open("optimal_thresholds.json", "w") as f:
    json.dump(thresholds, f, indent=4)

print("\nSaved to optimal_thresholds.json")