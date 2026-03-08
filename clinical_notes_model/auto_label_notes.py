import pandas as pd
import spacy
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# Load biomedical NER model
nlp = spacy.load("en_ner_bc5cdr_md")

print("Loading dataset...")

df = pd.read_csv("dataset/clean_clinical_notes.csv")

# Remove empty rows
df = df.dropna(subset=["clean_text"])

# Convert everything to string
df["clean_text"] = df["clean_text"].astype(str)

# Optional: limit dataset for faster testing
# df = df.sample(20000)

texts = df["clean_text"].tolist()

notes = []
labels = []

print("Starting automatic disease labeling...")

for text in tqdm(texts):

    doc = nlp(str(text))

    disease = None

    for ent in doc.ents:
        if ent.label_ == "DISEASE":
            disease = ent.text
            break

    if disease:
        notes.append(text)
        labels.append(disease)

# Create labeled dataset
labeled_df = pd.DataFrame({
    "text": notes,
    "label": labels
})

print("Encoding labels...")

# Convert disease labels to numeric classes
le = LabelEncoder()
labeled_df["label_id"] = le.fit_transform(labeled_df["label"])

# Save final dataset
labeled_df.to_csv("dataset/final_labeled_dataset.csv", index=False)

print("\nDataset labeled and encoded successfully.")
print("Saved as: dataset/final_labeled_dataset.csv")
print("Total labeled samples:", len(labeled_df))