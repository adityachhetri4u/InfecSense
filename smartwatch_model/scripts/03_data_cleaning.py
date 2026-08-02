"""
Phase 2: Data Cleaning
======================
Applies deterministic data cleaning to the raw dataset.
Fixes typos, converts error strings, handles mixed types,
and saves the cleaned dataset.

Run: python -m scripts.03_data_cleaning
"""

import os
import sys
import warnings
import pandas as pd

warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import phase_header, phase_complete, DATA_PROCESSED, ensure_dirs
from src.data_loader import load_raw_data, dataset_summary
from src.preprocessing import clean_data, encode_activity_level


def main():
    phase_header(2, "Data Cleaning")
    ensure_dirs()
    
    # Load raw data
    print("  Loading raw dataset...\n")
    df_raw = load_raw_data()
    
    print(f"\n  Raw dataset shape: {df_raw.shape}")
    print(f"  Raw dtypes:\n{df_raw.dtypes}\n")
    
    # Apply cleaning
    print("  Applying data cleaning...\n")
    df_clean, report = clean_data(df_raw)
    
    # Encode Activity Level
    print("\n  Encoding Activity Level...")
    df_clean = encode_activity_level(df_clean)
    
    # Summary of cleaned data
    print("\n" + "=" * 60)
    print("  CLEANING REPORT")
    print("=" * 60)
    for k, v in report.items():
        print(f"  {k}: {v}")
    
    print(f"\n  Cleaned Activity Level values:")
    if 'Activity Level' in df_clean.columns:
        print(f"  {df_clean['Activity Level'].value_counts().to_dict()}")
    
    print(f"\n  Stress Level stats (after cleaning):")
    if 'Stress Level' in df_clean.columns:
        print(f"  {df_clean['Stress Level'].describe()}")
    
    # Remaining missing values
    print(f"\n  Remaining missing values:")
    missing = df_clean.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        for col, count in missing.items():
            pct = count / len(df_clean) * 100
            print(f"    {col}: {count} ({pct:.1f}%)")
    else:
        print("    None!")
    
    # Dataset summary after cleaning
    print("\n  Cleaned dataset summary:")
    dataset_summary(df_clean)
    
    # Save cleaned data
    output_path = os.path.join(DATA_PROCESSED, "cleaned_data.csv")
    df_clean.to_csv(output_path, index=False)
    print(f"\n  → Saved cleaned data: {output_path}")
    print(f"  → Shape: {df_clean.shape}")
    
    phase_complete(2, "Data Cleaning")


if __name__ == "__main__":
    main()
