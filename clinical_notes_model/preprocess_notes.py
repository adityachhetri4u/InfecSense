import pandas as pd
import re

df = pd.read_csv("dataset/clinical_notes.csv")

def clean_text(text):

    text = str(text).lower()   # convert to string first

    text = re.sub(r'[^a-zA-Z ]', ' ', text)

    text = re.sub(r'\s+', ' ', text)

    return text


df["clean_text"] = df["clinical_note"].apply(clean_text)

df = df.sample(100000)  # optional: reduce dataset size

df.to_csv("dataset/clean_clinical_notes.csv", index=False)

print("Preprocessing complete")