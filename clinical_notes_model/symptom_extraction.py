import spacy
import pandas as pd

# load biomedical model
nlp = spacy.load("en_core_sci_sm")

# load dataset
df = pd.read_csv("dataset/clean_clinical_notes.csv")

texts = df["clean_text"].tolist()[:10]

for text in texts:
    doc = nlp(text)

    symptoms = []

    for ent in doc.ents:
        symptoms.append(ent.text)

    print("\nClinical Note:")
    print(text)

    print("Extracted Medical Terms:")
    print(symptoms)