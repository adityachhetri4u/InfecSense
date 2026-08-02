"""
Phase 4: Rule-Based Baseline Engine
=====================================
Establishes the deterministic rule-based baseline that all ML models must beat.
Generates risk labels for supervised learning experiments.

Run: python -m scripts.05_rule_based_baseline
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

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, save_figure,
                        save_results_csv, ensure_dirs, DATA_PROCESSED)
from src.preprocessing import impute_median
from src.rule_engine import RuleBasedRiskEngine
from src.evaluation import evaluate_model


NUMERIC_FEATURES = ['Heart Rate (BPM)', 'Blood Oxygen Level (%)',
                     'Step Count', 'Sleep Duration (hours)', 'Stress Level']


def main():
    phase_header(4, "Rule-Based Baseline Engine")
    ensure_dirs()
    
    # Load cleaned data
    df = pd.read_csv(os.path.join(DATA_PROCESSED, "cleaned_data.csv"))
    print(f"  Loaded: {df.shape[0]:,} rows\n")
    
    # Impute missing values for rule engine
    df_imp, _ = impute_median(df, NUMERIC_FEATURES)
    
    # Fit and score
    engine = RuleBasedRiskEngine(
        hr_high_pct=75,
        spo2_low_pct=25,
        sleep_low_pct=25,
        steps_low_pct=25,
        stress_high_threshold=7
    )
    engine.fit(df_imp)
    df_scored = engine.score(df_imp)
    
    # Print rules
    print(f"\n  {engine.get_rules_description()}")
    
    # Save labeled dataset
    output_path = os.path.join(DATA_PROCESSED, "labeled_data.csv")
    df_scored.to_csv(output_path, index=False)
    print(f"\n  → Saved labeled dataset: {output_path}")
    
    # ---- Evaluate as a baseline predictor ----
    # Split data
    from sklearn.model_selection import train_test_split
    
    feature_cols = NUMERIC_FEATURES.copy()
    if 'Activity_Level_Encoded' in df_scored.columns:
        feature_cols.append('Activity_Level_Encoded')
    
    df_valid = df_scored.dropna(subset=feature_cols + ['Rule_Binary_Label'])
    X = df_valid[feature_cols].values
    y = df_valid['Rule_Binary_Label'].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Rule engine predicts on test set
    df_test = df_valid.iloc[len(X_train):]
    y_pred_rules = engine.predict(df_test)
    
    # Since rules are deterministic and produce the labels, this measures consistency
    from sklearn.metrics import accuracy_score, classification_report
    
    # More meaningful: evaluate with a simpler threshold
    simple_engine = RuleBasedRiskEngine(
        hr_high_pct=90,  # Stricter thresholds
        spo2_low_pct=10,
        sleep_low_pct=10,
        steps_low_pct=10,
        stress_high_threshold=9
    )
    simple_engine.fit(df_imp)
    
    print("\n\n  STRICT THRESHOLD RULES (high bar):")
    print(f"  {simple_engine.get_rules_description()}")
    
    # ---- Visualizations ----
    print("\n  Generating visualizations...")
    
    # 1. Risk Score Distribution
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Rule-Based Baseline Analysis', fontsize=16, fontweight='bold', y=1.02)
    
    # Risk score histogram
    axes[0].hist(df_scored['Rule_Risk_Score'], bins=20, color='#2196F3',
                alpha=0.7, edgecolor='white')
    axes[0].axvline(0.6, color='red', linestyle='--', linewidth=2, label='Risk Threshold (0.6)')
    axes[0].set_xlabel('Risk Score')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Risk Score Distribution')
    axes[0].legend()
    
    # Risk category distribution
    risk_counts = df_scored['Rule_Risk_Label'].value_counts()
    colors = {'Low Risk': '#4CAF50', 'Moderate Risk': '#FFC107', 'High Risk': '#FF5722'}
    bar_colors = [colors.get(x, '#999') for x in risk_counts.index]
    axes[1].bar(risk_counts.index, risk_counts.values, color=bar_colors, alpha=0.8)
    axes[1].set_ylabel('Count')
    axes[1].set_title('Risk Category Distribution')
    for i, (label, count) in enumerate(zip(risk_counts.index, risk_counts.values)):
        axes[1].text(i, count + 30, f'{count:,}', ha='center', fontsize=11)
    
    # Individual flag frequencies
    flag_cols = [c for c in df_scored.columns if c.startswith('Rule_') and c.endswith('_Flag')]
    if flag_cols:
        flag_rates = df_scored[flag_cols].mean()
        flag_names = [c.replace('Rule_', '').replace('_Flag', '') for c in flag_cols]
        axes[2].barh(flag_names, flag_rates.values, color='#9C27B0', alpha=0.7)
        axes[2].set_xlabel('Flag Rate')
        axes[2].set_title('Individual Flag Frequencies')
        for i, v in enumerate(flag_rates.values):
            axes[2].text(v + 0.01, i, f'{v:.1%}', va='center')
    
    plt.tight_layout()
    save_figure(fig, 'rule_baseline.png', 'model_comparison')
    plt.close(fig)
    
    # 2. Feature distributions by risk category
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Feature Distributions by Risk Category', fontsize=16, fontweight='bold', y=1.02)
    axes = axes.flatten()
    
    for i, col in enumerate(NUMERIC_FEATURES):
        if col in df_scored.columns:
            for risk_label in ['Low Risk', 'Moderate Risk', 'High Risk']:
                subset = df_scored[df_scored['Rule_Risk_Label'] == risk_label][col].dropna()
                axes[i].hist(subset, bins=30, alpha=0.5, label=risk_label,
                           color=colors.get(risk_label, '#999'))
            axes[i].set_title(col, fontsize=10)
            axes[i].legend(fontsize=8)
    
    axes[5].set_visible(False)
    plt.tight_layout()
    save_figure(fig, 'features_by_risk.png', 'model_comparison')
    plt.close(fig)
    
    # Save baseline metrics
    baseline_results = [{
        'Model': 'Rule-Based Engine',
        'Description': 'Deterministic percentile-based thresholds',
        'Risk_Threshold': 0.6,
        'Positive_Rate': (df_scored['Rule_Binary_Label'] == 1).mean(),
        'N_High_Risk': (df_scored['Rule_Risk_Label'] == 'High Risk').sum(),
        'N_Moderate_Risk': (df_scored['Rule_Risk_Label'] == 'Moderate Risk').sum(),
        'N_Low_Risk': (df_scored['Rule_Risk_Label'] == 'Low Risk').sum(),
    }]
    save_results_csv(baseline_results, "rule_baseline.csv")
    
    phase_complete(4, "Rule-Based Baseline Engine")


if __name__ == "__main__":
    main()
