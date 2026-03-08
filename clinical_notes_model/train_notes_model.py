import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
from tqdm import tqdm

class ClinicalDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):

        text = str(self.texts[idx])

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt"
        )

        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx])

        return item


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    df = pd.read_csv("dataset/clean_clinical_notes.csv")

    df = df.dropna(subset=["clean_text"])
    df["clean_text"] = df["clean_text"].astype(str)

    texts = df["clean_text"].tolist()
    labels = [0] * len(texts)

    tokenizer = BertTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")

    dataset = ClinicalDataset(texts, labels, tokenizer)

    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)

    model = BertForSequenceClassification.from_pretrained(
        "emilyalsentzer/Bio_ClinicalBERT",
        num_labels=2
    )

    model.to(device)

    optimizer = AdamW(model.parameters(), lr=2e-5)

    epochs = 4

    model.train()

    for epoch in range(epochs):

        print(f"\nEpoch {epoch+1}/{epochs}")

        total_loss = 0

        for batch in tqdm(loader):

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

            total_loss += loss.item()

        print("Average Loss:", total_loss / len(loader))

    model.save_pretrained("clinical_model")
    tokenizer.save_pretrained("clinical_model")

    print("\nTraining completed and model saved.")