"""
Data loader for the Smartwatch ML Research project.
Handles loading, initial inspection, and type detection of the raw dataset.
"""

import pandas as pd
import numpy as np
import os
from src.utils import RAW_DATASET


def load_raw_data(filepath=None):
    """
    Load the raw unclean smartwatch dataset.
    
    Parameters
    ----------
    filepath : str, optional
        Path to the CSV. Defaults to the project's raw dataset path.
    
    Returns
    -------
    pd.DataFrame
        Raw dataframe as-is from CSV (no cleaning applied).
    """
    path = filepath or RAW_DATASET
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")
    
    df = pd.read_csv(path)
    print(f"  Loaded: {path}")
    print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Memory: {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
    return df


def dataset_summary(df):
    """
    Print a comprehensive summary of the dataset.
    
    Parameters
    ----------
    df : pd.DataFrame
        The dataset to summarize.
    
    Returns
    -------
    dict
        Summary statistics.
    """
    summary = {
        'n_rows': len(df),
        'n_cols': len(df.columns),
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'missing_counts': df.isnull().sum().to_dict(),
        'missing_pcts': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        'duplicates': df.duplicated().sum(),
        'memory_mb': df.memory_usage(deep=True).sum() / 1024 / 1024,
    }
    
    print("\n  ┌─────────────────────────────────────┐")
    print("  │       DATASET SUMMARY               │")
    print("  ├─────────────────────────────────────┤")
    print(f"  │  Rows:        {summary['n_rows']:>20,} │")
    print(f"  │  Columns:     {summary['n_cols']:>20} │")
    print(f"  │  Duplicates:  {summary['duplicates']:>20,} │")
    print(f"  │  Memory:      {summary['memory_mb']:>17.2f} MB │")
    print("  └─────────────────────────────────────┘")
    
    print("\n  Missing Values:")
    print(f"  {'Column':<30} {'Missing':>8} {'Pct':>8}")
    print(f"  {'─' * 48}")
    for col in df.columns:
        missing = summary['missing_counts'][col]
        pct = summary['missing_pcts'][col]
        flag = " ⚠" if pct > 0 else ""
        print(f"  {col:<30} {missing:>8} {pct:>7.1f}%{flag}")
    
    print(f"\n  Data Types:")
    print(f"  {'Column':<30} {'Type':>15}")
    print(f"  {'─' * 48}")
    for col, dtype in summary['dtypes'].items():
        print(f"  {col:<30} {str(dtype):>15}")
    
    return summary
