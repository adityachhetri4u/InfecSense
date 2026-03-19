import pandas as pd

df = pd.read_csv("dataset/final_labeled_dataset.csv")

def normalize(label):

    label = label.lower()

    # ----------------------------
    # Respiratory diseases
    # ----------------------------
    if "pneumonia" in label:
        return "pneumonia"
    elif "bronchitis" in label:
        return "bronchitis"
    elif "asthma" in label:
        return "asthma"
    elif "copd" in label:
        return "copd"

    # ----------------------------
    # Heart diseases
    # ----------------------------
    elif "heart failure" in label:
        return "heart failure"
    elif "cardiovascular" in label or "heart disease" in label:
        return "heart disease"

    # ----------------------------
    # Metabolic
    # ----------------------------
    elif "diabetes" in label:
        return "diabetes"

    # ----------------------------
    # Kidney
    # ----------------------------
    elif "kidney" in label or "renal" in label:
        return "kidney disease"

    # ----------------------------
    # Infection
    # ----------------------------
    elif "infection" in label or "infectious" in label:
        return "infection"

    # ----------------------------
    # Cancer
    # ----------------------------
    elif "cancer" in label or "tumor" in label:
        return "cancer"

    # ----------------------------
    # Default
    # ----------------------------
    else:
        return "other"

df["label"] = df["label"].apply(normalize)

df.to_csv("dataset/normalized_smart.csv", index=False)

print("Smart normalization complete")