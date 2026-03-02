import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import densenet121
import torchvision.transforms as transforms
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# ==========================
# CONFIG
# ==========================
IMAGE_DIR = "images"
CSV_PATH = "Data_Entry_2017_v2020.csv"
MODEL_PATH = "best_densenet_model.pth"
NUM_CLASSES = 14
BATCH_SIZE = 8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==========================
# LOAD DATA
# ==========================
df = pd.read_csv(CSV_PATH)
df = df[df["Finding Labels"] != "No Finding"]
df["Finding Labels"] = df["Finding Labels"].apply(lambda x: x.split("|"))

mlb = MultiLabelBinarizer()
labels = mlb.fit_transform(df["Finding Labels"])

print("Classes:", mlb.classes_)

train_df, val_df, train_labels, val_labels = train_test_split(
    df, labels, test_size=0.2, random_state=42
)

# ==========================
# DATASET
# ==========================
class ChestDataset(Dataset):
    def __init__(self, dataframe, labels, image_dir, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.labels = labels
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_name = os.path.join(
            self.image_dir,
            self.dataframe.loc[idx, "Image Index"]
        )
        image = Image.open(img_name).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, label

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_dataset = ChestDataset(val_df, val_labels, IMAGE_DIR, val_transform)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# ==========================
# LOAD MODEL (DenseNet)
# ==========================
model = densenet121(weights=None)
model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# ==========================
# EVALUATION
# ==========================
all_preds = []
all_targets = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        probs = torch.sigmoid(outputs).cpu().numpy()

        all_preds.append(probs)
        all_targets.append(labels.cpu().numpy())

all_preds = np.vstack(all_preds)
all_targets = np.vstack(all_targets)

print("\nAUC Per Class:\n")

auc_scores = []

for i in range(NUM_CLASSES):
    try:
        auc = roc_auc_score(all_targets[:, i], all_preds[:, i])
    except:
        auc = 0
    auc_scores.append(auc)
    print(f"{mlb.classes_[i]} : {auc:.3f}")

mean_auc = np.mean(auc_scores)

print("\nMean AUC:", round(mean_auc, 4))