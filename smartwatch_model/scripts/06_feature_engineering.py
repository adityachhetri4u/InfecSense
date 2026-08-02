"""
Phase 5: Feature Engineering
===============================
Creates derived physiological features, saves the engineered dataset,
and runs an initial comparison (raw features vs engineered features).

Hypothesis E1: Engineered features outperform raw features.

Run: python -m scripts.06_feature_engineering
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from tqdm import tqdm

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, print_metrics_table,
                        save_results_csv, save_figure, ensure_dirs, DATA_PROCESSED)
from src.preprocessing import impute_median
from src.feature_engineering import engineer_features, get_feature_columns
from src.rule_engine import RuleBasedRiskEngine
from src.evaluation import evaluate_model


NUMERIC_FEATURES = ['Heart Rate (BPM)', 'Blood Oxygen Level (%)',
                     'Step Count', 'Sleep Duration (hours)', 'Stress Level']


def main():
    phase_header(5, "Feature Engineering")
    ensure_dirs()
    
    # Load labeled data from Phase 4
    df = pd.read_csv(os.path.join(DATA_PROCESSED, "labeled_data.csv"))
    print(f"  Loaded labeled data: {df.shape[0]:,} rows × {df.shape[1]} columns\n")
    
    # Impute missing values before engineering
    df_imp, _ = impute_median(df, NUMERIC_FEATURES)
    
    # Engineer features
    df_eng, new_features = engineer_features(df_imp)
    
    # Save engineered dataset
    output_path = os.path.join(DATA_PROCESSED, "engineered_features.csv")
    df_eng.to_csv(output_path, index=False)
    print(f"\n  → Saved: {output_path}")
    print(f"  → Shape: {df_eng.shape}")
    
    # ---- Hypothesis E1: Raw vs Engineered Features ----
    print("\n" + "=" * 70)
    print("  HYPOTHESIS E1: Raw vs Engineered Features")
    print("=" * 70)
    
    # Raw features
    raw_features = [c for c in NUMERIC_FEATURES if c in df_eng.columns]
    if 'Activity_Level_Encoded' in df_eng.columns:
        raw_features.append('Activity_Level_Encoded')
    
    # All features (raw + engineered)
    all_features = get_feature_columns(df_eng, include_engineered=True)
    # Remove target-related columns
    exclude = ['Rule_Risk_Score', 'Rule_Binary_Label', 'Rule_HR_Flag',
               'Rule_SpO2_Flag', 'Rule_Sleep_Flag', 'Rule_Steps_Flag',
               'Rule_Stress_Flag']
    all_features = [c for c in all_features if c not in exclude]
    
    target = 'Rule_Binary_Label'
    df_valid = df_eng.dropna(subset=all_features + [target])
    
    X_raw = df_valid[raw_features].values
    X_eng = df_valid[all_features].values
    y = df_valid[target].values
    
    print(f"\n  Raw features ({len(raw_features)}): {raw_features}")
    print(f"  All features ({len(all_features)}): {all_features}")
    
    # Train-test split
    X_raw_train, X_raw_test, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )
    X_eng_train, X_eng_test, _, _ = train_test_split(
        X_eng, y, test_size=0.2, random_state=42, stratify=y
    )
    
    results = []
    
    # Train with raw features
    print("\n  Training RF with raw features...")
    rf_raw = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf_raw.fit(X_raw_train, y_train)
    raw_metrics = evaluate_model(rf_raw, X_raw_test, y_test, "RF (Raw Features)")
    results.append(raw_metrics)
    
    # Train with engineered features
    print("  Training RF with engineered features...")
    rf_eng = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf_eng.fit(X_eng_train, y_train)
    eng_metrics = evaluate_model(rf_eng, X_eng_test, y_test, "RF (All Features)")
    results.append(eng_metrics)
    
    print_metrics_table(results, "Hypothesis E1: Raw vs Engineered Features")
    save_results_csv(results, "feature_engineering_comparison.csv")
    
    # ---- Feature Importance ----
    print("\n  Feature Importance (Engineered Model):")
    importances = rf_eng.feature_importances_
    feat_imp = pd.DataFrame({
        'Feature': all_features,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print(f"\n  {'Feature':<35} {'Importance':>12}")
    print(f"  {'─' * 49}")
    for _, row in feat_imp.head(15).iterrows():
        bar = '█' * int(row['Importance'] * 100)
        print(f"  {row['Feature']:<35} {row['Importance']:>12.4f} {bar}")
    
    # Save feature importance
    feat_imp.to_csv(os.path.join(DATA_PROCESSED, "feature_importance.csv"), index=False)
    
    # ---- Visualization ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Feature Engineering Analysis', fontsize=16, fontweight='bold', y=1.02)
    
    # Feature importance bar chart
    top_n = min(15, len(feat_imp))
    top_feat = feat_imp.head(top_n)
    colors = ['#FF5722' if f in new_features else '#2196F3' for f in top_feat['Feature']]
    axes[0].barh(top_feat['Feature'][::-1], top_feat['Importance'][::-1],
                color=colors[::-1], alpha=0.8)
    axes[0].set_xlabel('Importance')
    axes[0].set_title(f'Top {top_n} Features by Importance\n(Red=Engineered, Blue=Raw)')
    
    # Raw vs Engineered comparison
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC']
    raw_vals = [raw_metrics.get(m, 0) for m in metrics_names]
    eng_vals = [eng_metrics.get(m, 0) for m in metrics_names]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    bars1 = axes[1].bar(x - width/2, raw_vals, width, label='Raw Features',
                        color='#2196F3', alpha=0.8)
    bars2 = axes[1].bar(x + width/2, eng_vals, width, label='Engineered Features',
                        color='#FF5722', alpha=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics_names)
    axes[1].set_ylabel('Score')
    axes[1].set_title('Raw vs Engineered Features')
    axes[1].legend()
    axes[1].set_ylim(0, 1.1)
    
    # Add value labels
    for bar in bars1:
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    save_figure(fig, 'feature_engineering.png', 'model_comparison')
    plt.close(fig)
    
    # ---- Conclusion ----
    f1_diff = eng_metrics['F1'] - raw_metrics['F1']
    print(f"\n  Hypothesis E1 Result:")
    if f1_diff > 0.01:
        print(f"  ✓ SUPPORTED: Engineered features improve F1 by {f1_diff:.4f}")
    elif f1_diff > -0.01:
        print(f"  ~ INCONCLUSIVE: Difference ({f1_diff:.4f}) is marginal")
    else:
        print(f"  ✗ NOT SUPPORTED: Engineered features decreased F1 by {abs(f1_diff):.4f}")
    
    phase_complete(5, "Feature Engineering")


if __name__ == "__main__":
    main()
