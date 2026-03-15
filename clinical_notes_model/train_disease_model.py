import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ---------------------------
# GPU setup
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------------------------
# Load dataset
# ---------------------------
df = pd.read_csv("dataset/final_labeled_dataset_filtered.csv")

df = df.dropna(subset=["text", "label_id"])

texts = df["text"].astype(str).tolist()
labels = df["label_id"].tolist()

# ---------------------------
# Train / validation split
# ---------------------------
train_texts, val_texts, train_labels, val_labels = train_test_split(
    texts, labels, test_size=0.1, random_state=42
)

# ---------------------------
# Load tokenizer
# ---------------------------
tokenizer = BertTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")


class ClinicalDataset(Dataset):

    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):

        encoding = tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt"
        )

        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx])

        return item


# ---------------------------
# Create datasets
# ---------------------------
train_dataset = ClinicalDataset(train_texts, train_labels)
val_dataset = ClinicalDataset(val_texts, val_labels)

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    num_workers=0
)

# ---------------------------
# Load model
# ---------------------------
num_labels = len(set(labels))

print("Total disease classes:", num_labels)

model = BertForSequenceClassification.from_pretrained(
    "emilyalsentzer/Bio_ClinicalBERT",
    num_labels=num_labels
)

model.to(device)

optimizer = AdamW(model.parameters(), lr=2e-5)

epochs = 3

# ---------------------------
# Training loop
# ---------------------------
for epoch in range(epochs):

    print(f"\nEpoch {epoch+1}/{epochs}")

    model.train()
    train_loss = 0

    for batch in tqdm(train_loader):

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        train_loss += loss.item()

    print("Train Loss:", train_loss / len(train_loader))

    # ---------------------------
    # Validation
    # ---------------------------
    model.eval()
    val_loss = 0

    with torch.no_grad():

        for batch in val_loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            val_loss += outputs.loss.item()

    print("Validation Loss:", val_loss / len(val_loader))


# ---------------------------
# Save trained model
# ---------------------------
model.save_pretrained("disease_model")
tokenizer.save_pretrained("disease_model")

print("\nTraining completed and model saved.")