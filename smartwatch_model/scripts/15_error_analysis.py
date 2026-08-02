"""
Phase 14: Error Analysis
========================
Analyzes False Positives (FP) and False Negatives (FN) to understand
where the tuned model fails and identify potential data quality issues
or edge cases.

Run: python -m scripts.15_error_analysis
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, save_figure, 
                        ensure_dirs, DATA_PROCESSED, MODELS_DIR)
from src.feature_engineering import get_feature_columns


def main():
    phase_header(14, "Error Analysis")
    ensure_dirs()
    
    # Load dataset
    path = os.path.join(DATA_PROCESSED, "data_final_labeled.csv")
    if not os.path.exists(path):
        print(f"  ⚠ Error: {path} not found.")
        return
        
    df = pd.read_csv(path)
    
    target = 'Final_Target_Label'
    all_features = get_feature_columns(df, include_engineered=True)
    exclude = ['Rule_Risk_Score', 'Rule_Binary_Label', 'Rule_HR_Flag',
               'Rule_SpO2_Flag', 'Rule_Sleep_Flag', 'Rule_Steps_Flag',
               'Rule_Stress_Flag', 'Combined_Flag_Score', 
               'Hybrid_Union_Label', 'Hybrid_Intersection_Label',
               'Final_Target_Label']
    exclude += [c for c in df.columns if c.startswith('Unsupervised_')]
    
    features = [c for c in all_features if c not in exclude]
    df_valid = df.dropna(subset=features + [target])
    
    X = df_valid[features].values
    y = df_valid[target].values
    
    # Predict on entire dataset using cross_val_predict to avoid data leakage
    # while analyzing errors on the whole dataset
    from sklearn.model_selection import cross_val_predict
    
    params_path = os.path.join(MODELS_DIR, "best_xgb_params.csv")
    if os.path.exists(params_path):
        best_params = pd.read_csv(params_path).iloc[0].to_dict()
    else:
        best_params = {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.05, 'use_label_encoder': False}
    
    if 'max_depth' in best_params: best_params['max_depth'] = int(best_params['max_depth'])
    if 'n_estimators' in best_params: best_params['n_estimators'] = int(best_params['n_estimators'])
    if 'min_child_weight' in best_params: best_params['min_child_weight'] = int(best_params['min_child_weight'])
    
    model = XGBClassifier(**best_params, random_state=42)
    print("  Generating out-of-fold predictions for error analysis...")
    y_pred = cross_val_predict(model, X, y, cv=5, n_jobs=-1)
    
    # Categorize predictions
    tp = (y == 1) & (y_pred == 1)
    tn = (y == 0) & (y_pred == 0)
    fp = (y == 0) & (y_pred == 1)
    fn = (y == 1) & (y_pred == 0)
    
    df_valid['Prediction_Type'] = 'Unknown'
    df_valid.loc[tp, 'Prediction_Type'] = 'True Positive'
    df_valid.loc[tn, 'Prediction_Type'] = 'True Negative'
    df_valid.loc[fp, 'Prediction_Type'] = 'False Positive'
    df_valid.loc[fn, 'Prediction_Type'] = 'False Negative'
    
    print(f"\n  Confusion Matrix Breakdown:")
    print(f"    True Positives:  {tp.sum():,}")
    print(f"    True Negatives:  {tn.sum():,}")
    print(f"    False Positives: {fp.sum():,}")
    print(f"    False Negatives: {fn.sum():,}")
    
    # Visualize feature distributions across prediction types
    print("\n  Generating error analysis plots...")
    
    # Key physiological features
    plot_features = ['Heart Rate (BPM)', 'Blood Oxygen Level (%)', 'Sleep Duration (hours)', 'Stress Level']
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Feature Distributions by Prediction Type (Error Analysis)', fontsize=16, fontweight='bold', y=1.02)
    axes = axes.flatten()
    
    colors = {
        'True Positive': '#4CAF50',  # Green
        'True Negative': '#2196F3',  # Blue
        'False Positive': '#FF9800', # Orange
        'False Negative': '#F44336'  # Red
    }
    
    for i, feature in enumerate(plot_features):
        if feature in df_valid.columns:
            sns.boxplot(x='Prediction_Type', y=feature, data=df_valid, 
                        palette=colors, ax=axes[i],
                        order=['True Negative', 'True Positive', 'False Positive', 'False Negative'])
            axes[i].set_title(feature)
            axes[i].set_xlabel('')
            axes[i].tick_params(axis='x', rotation=15)
            
    plt.tight_layout()
    save_figure(fig, 'error_analysis_boxplots.png', 'error_analysis')
    plt.close(fig)
    
    # Save the errors to CSV for manual inspection
    errors_df = df_valid[df_valid['Prediction_Type'].isin(['False Positive', 'False Negative'])]
    output_path = os.path.join(DATA_PROCESSED, "error_analysis_samples.csv")
    errors_df.to_csv(output_path, index=False)
    print(f"  → Saved error samples for manual review: {output_path}")
    
    phase_complete(14, "Error Analysis")


if __name__ == "__main__":
    main()
