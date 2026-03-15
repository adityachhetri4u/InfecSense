import pandas as pd
from sklearn.preprocessing import LabelEncoder

print("Loading dataset...")

df = pd.read_csv("dataset/final_labeled_dataset.csv")

# -------------------------
# Step 1: Remove rare diseases
# -------------------------

min_samples = 50   # keep diseases appearing at least 50 times

print("Filtering rare diseases...")

df = df[df["label"].map(df["label"].value_counts()) >= min_samples]

# -------------------------
# Step 2: Reset index
# -------------------------

df = df.reset_index(drop=True)

# -------------------------
# Step 3: Encode labels again
# -------------------------

print("Re-encoding labels...")

label_encoder = LabelEncoder()

df["label_id"] = label_encoder.fit_transform(df["label"])

# -------------------------
# Step 4: Save dataset
# -------------------------

output_path = "dataset/final_labeled_dataset_filtered.csv"

df.to_csv(output_path, index=False)

print("\nFiltering complete.")
print("Saved file:", output_path)
print("Total samples:", len(df))
print("Total disease classes:", df["label"].nunique())