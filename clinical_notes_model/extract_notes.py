import os
import xml.etree.ElementTree as ET
import pandas as pd
from multiprocessing import Pool, cpu_count

folder = "dataset/PMC003xxxxxx"

files = [f for f in os.listdir(folder) if f.endswith(".xml")]


def extract_text(file):

    path = os.path.join(folder, file)
    notes = []

    try:
        tree = ET.parse(path)
        root = tree.getroot()

        for abstract in root.iter("abstract"):
            text = "".join(abstract.itertext())
            notes.append(text)

    except:
        pass

    return notes


if __name__ == "__main__":

    with Pool(cpu_count()) as p:
        results = p.map(extract_text, files)

    notes = [note for sublist in results for note in sublist]

    df = pd.DataFrame(notes, columns=["clinical_note"])

    df.to_csv("dataset/clinical_notes.csv", index=False)

    print("Extraction complete")