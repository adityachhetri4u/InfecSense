"""
Utility functions for the Smartwatch ML Research project.
Provides progress bar wrappers, logging, and common helpers.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import datetime

# Fix Windows console encoding to support Unicode
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')



# ============================================================
# Project Paths
# ============================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_RAW = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")
DATA_SPLITS = os.path.join(PROJECT_ROOT, "data", "splits")
RESULTS_FIGURES = os.path.join(PROJECT_ROOT, "results", "figures")
RESULTS_TABLES = os.path.join(PROJECT_ROOT, "results", "tables")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

RAW_DATASET = os.path.join(DATA_RAW, "unclean_smartwatch_health_data.csv")


def ensure_dirs():
    """Create all output directories if they don't exist."""
    for d in [DATA_PROCESSED, DATA_SPLITS, RESULTS_FIGURES, RESULTS_TABLES, MODELS_DIR]:
        os.makedirs(d, exist_ok=True)
    for sub in ["eda", "preprocessing", "model_comparison", "explainability",
                 "ablation", "robustness", "calibration", "error_analysis"]:
        os.makedirs(os.path.join(RESULTS_FIGURES, sub), exist_ok=True)


# ============================================================
# Progress Bar Helpers
# ============================================================
def phase_header(phase_num, title):
    """Print a formatted phase header."""
    width = 70
    print("\n" + "=" * width)
    print(f"  PHASE {phase_num}: {title.upper()}")
    print("=" * width)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * width + "\n")


def phase_complete(phase_num, title):
    """Print a formatted phase completion message."""
    width = 70
    print("\n" + "-" * width)
    print(f"  ✓ PHASE {phase_num} COMPLETE: {title.upper()}")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * width + "\n")


def train_models_with_progress(models_dict, X_train, y_train, desc="Training models"):
    """
    Train multiple models with a tqdm progress bar.
    
    Parameters
    ----------
    models_dict : dict
        {model_name: model_instance}
    X_train : array-like
        Training features.
    y_train : array-like
        Training labels.
    desc : str
        Progress bar description.
    
    Returns
    -------
    dict : {model_name: fitted_model}
    """
    fitted = {}
    pbar = tqdm(models_dict.items(), desc=desc, unit="model",
                bar_format='{l_bar}{bar:30}{r_bar}{bar:-10b}')
    for name, model in pbar:
        pbar.set_postfix_str(f"{name}")
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start
        pbar.set_postfix_str(f"{name} ({elapsed:.1f}s)")
        fitted[name] = model
    return fitted


def print_metrics_table(results_list, title="Model Comparison"):
    """
    Print a formatted metrics table.
    
    Parameters
    ----------
    results_list : list of dict
        Each dict has keys: Model, Accuracy, Precision, Recall, F1, ROC_AUC, Train_Time
    title : str
        Table title.
    """
    print(f"\n{'─' * 100}")
    print(f"  {title}")
    print(f"{'─' * 100}")
    header = f"  {'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'ROC-AUC':>10} {'Time(s)':>10}"
    print(header)
    print(f"  {'─' * 93}")
    for r in results_list:
        row = (f"  {r['Model']:<25} "
               f"{r.get('Accuracy', 0):>10.4f} "
               f"{r.get('Precision', 0):>10.4f} "
               f"{r.get('Recall', 0):>10.4f} "
               f"{r.get('F1', 0):>10.4f} "
               f"{r.get('ROC_AUC', 0):>10.4f} "
               f"{r.get('Train_Time', 0):>10.2f}")
        print(row)
    print(f"{'─' * 100}\n")


def save_results_csv(results_list, filename, subdir=""):
    """Save results list of dicts to CSV."""
    path = os.path.join(RESULTS_TABLES, subdir, filename) if subdir else os.path.join(RESULTS_TABLES, filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame(results_list)
    df.to_csv(path, index=False)
    print(f"  → Saved: {path}")
    return path


def save_figure(fig, filename, subdir="eda"):
    """Save a matplotlib figure to the results directory."""
    path = os.path.join(RESULTS_FIGURES, subdir, filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"  → Saved: {path}")
    return path
