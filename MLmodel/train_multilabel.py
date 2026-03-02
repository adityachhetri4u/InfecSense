import os
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import densenet121, DenseNet121_Weights

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import roc_auc_score


# ==========================
# DATASET CLASS (MUST BE GLOBAL FOR WINDOWS)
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


def main():

    # ==========================
    # CONFIG
    # ==========================
    IMAGE_DIR = "images"
    CSV_PATH = "Data_Entry_2017_v2020.csv"
    BATCH_SIZE = 16
    EPOCHS = 15
    NUM_CLASSES = 14
    LR = 1e-4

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
    # CLASS WEIGHTING
    # ==========================
    label_counts = train_labels.sum(axis=0)
    total_samples = train_labels.shape[0]

    pos_weight = (total_samples - label_counts) / (label_counts + 1e-6)
    pos_weight = torch.tensor(pos_weight, dtype=torch.float32).to(device)

    # ==========================
    # TRANSFORMS
    # ==========================
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # ==========================
    # DATASETS & DATALOADERS
    # ==========================
    train_dataset = ChestDataset(train_df, train_labels, IMAGE_DIR, train_transform)
    val_dataset = ChestDataset(val_df, val_labels, IMAGE_DIR, val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,   # safe value for Windows
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    # ==========================
    # MODEL
    # ==========================
    weights = DenseNet121_Weights.DEFAULT
    model = densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        patience=2,
        factor=0.5
    )

    # ==========================
    # TRAINING LOOP
    # ==========================
    best_auc = 0

    for epoch in range(EPOCHS):

        # ----- TRAIN -----
        model.train()
        train_loss = 0

        for images, labels in tqdm(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ----- VALIDATION -----
        model.eval()
        val_loss = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                probs = torch.sigmoid(outputs).cpu().numpy()
                all_preds.append(probs)
                all_targets.append(labels.cpu().numpy())

        val_loss /= len(val_loader)

        all_preds = np.vstack(all_preds)
        all_targets = np.vstack(all_targets)

        auc_scores = []
        for i in range(NUM_CLASSES):
            try:
                auc = roc_auc_score(all_targets[:, i], all_preds[:, i])
            except:
                auc = 0
            auc_scores.append(auc)

        mean_auc = np.mean(auc_scores)

        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Mean AUC: {mean_auc:.4f}")

        scheduler.step(mean_auc)

        if mean_auc > best_auc:
            best_auc = mean_auc
            torch.save(model.state_dict(), "best_densenet_model.pth")
            print("Saved best model!")

    print("\nTraining Complete")
    print("Best Mean AUC:", best_auc)


if __name__ == "__main__":
    main()