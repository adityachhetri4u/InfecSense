import torch
from transformers import BertTokenizer, BertForSequenceClassification
import pandas as pd
import spacy
import re

# ----------------------------
# Device setup
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ----------------------------
# Load trained model
# ----------------------------
model = BertForSequenceClassification.from_pretrained("disease_model")
tokenizer = BertTokenizer.from_pretrained("disease_model")

model.to(device)
model.eval()

# ----------------------------
# Load label mapping
# ----------------------------
df = pd.read_csv("dataset/final_labeled_dataset_filtered.csv")

labels = df["label"].astype(str).unique()
label_map = dict(enumerate(labels))

# ----------------------------
# Load biomedical NLP model
# ----------------------------
nlp = spacy.load("en_ner_bc5cdr_md")

print("Model + NLP loaded successfully")

# ----------------------------
# Prediction loop
# ----------------------------
while True:

    text = input("\nEnter clinical note (or type 'exit'): ")

    if text.lower() == "exit":
        break

    # ----------------------------
    # STEP 1: Extract medical terms
    # ----------------------------
    doc = nlp(text)

    extracted_terms = []

    for ent in doc.ents:
        terms = re.split(r'\s+', ent.text)
        extracted_terms.extend(terms)

    # remove duplicates
    extracted_terms = list(set(extracted_terms))

    print("Extracted terms:", extracted_terms)

    # ----------------------------
    # STEP 2: Combine inputs
    # ----------------------------
    if len(extracted_terms) == 0:
        processed_text = text
    else:
        processed_text = " ".join(extracted_terms) + " " + text

    # ----------------------------
    # STEP 3: Tokenize
    # ----------------------------
    inputs = tokenizer(
        processed_text,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt"
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    # ----------------------------
    # STEP 4: Predict
    # ----------------------------
    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)

    # Top 5 predictions
    topk = torch.topk(probs, k=5)

    print("\nTop Predictions:")

    for i in range(5):
        cls = topk.indices[0][i].item()
        conf = topk.values[0][i].item()
        disease = label_map.get(cls, "Unknown")

        print(f"{i+1}. {disease} ({round(conf, 3)})")