"""
Phase 11: Statistical Tests
============================
Performs statistical hypothesis testing (McNemar's test and Bootstrap Confidence
Intervals) to compare the tuned Hybrid XGBoost model against the Rule-Based Baseline.

Hypothesis S1: The data-driven model significantly outperforms the rule-based baseline.

Run: python -m scripts.12_statistical_tests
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
from sklearn.metrics import f1_score, accuracy_score
from statsmodels.stats.contingency_tables import mcnemar
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, save_figure, 
                        ensure_dirs, DATA_PROCESSED, MODELS_DIR)
from src.feature_engineering import get_feature_columns
from src.rule_engine import RuleBasedRiskEngine
from tqdm import tqdm


def get_bootstrap_metrics(y_true, y_pred, n_bootstraps=1000):
    """Calculate bootstrap confidence intervals for F1 and Accuracy."""
    bootstrapped_f1 = []
    bootstrapped_acc = []
    rng = np.random.RandomState(42)
    
    for i in range(n_bootstraps):
        indices = rng.randint(0, len(y_pred), len(y_pred))
        if len(np.unique(y_true[indices])) < 2:
            continue
        
        bootstrapped_f1.append(f1_score(y_true[indices], y_pred[indices], zero_division=0))
        bootstrapped_acc.append(accuracy_score(y_true[indices], y_pred[indices]))
        
    return {
        'F1_mean': np.mean(bootstrapped_f1),
        'F1_ci_lower': np.percentile(bootstrapped_f1, 2.5),
        'F1_ci_upper': np.percentile(bootstrapped_f1, 97.5),
        'Acc_mean': np.mean(bootstrapped_acc),
        'Acc_ci_lower': np.percentile(bootstrapped_acc, 2.5),
        'Acc_ci_upper': np.percentile(bootstrapped_acc, 97.5),
        'F1_dist': bootstrapped_f1
    }


def main():
    phase_header(11, "Statistical Tests")
    ensure_dirs()
    
    # Load dataset with final labels
    path = os.path.join(DATA_PROCESSED, "data_final_labeled.csv")
    if not os.path.exists(path):
        print(f"  ⚠ Error: {path} not found. Run Phase 8 first.")
        return
        
    df = pd.read_csv(path)
    print(f"  Loaded dataset: {df.shape[0]:,} rows\n")
    
    # Target and Features
    target = 'Final_Target_Label'
    rule_target = 'Rule_Binary_Label'
    
    all_features = get_feature_columns(df, include_engineered=True)
    exclude = ['Rule_Risk_Score', 'Rule_Binary_Label', 'Rule_HR_Flag',
               'Rule_SpO2_Flag', 'Rule_Sleep_Flag', 'Rule_Steps_Flag',
               'Rule_Stress_Flag', 'Combined_Flag_Score', 
               'Hybrid_Union_Label', 'Hybrid_Intersection_Label',
               'Final_Target_Label']
    exclude += [c for c in df.columns if c.startswith('Unsupervised_')]
    
    features = [c for c in all_features if c not in exclude]
    df_valid = df.dropna(subset=features + [target, rule_target])
    
    X = df_valid[features].values
    y = df_valid[target].values
    
    # Train-test split
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(y)), test_size=0.2, random_state=42, stratify=y
    )
    
    # Get ground truth from the rule baseline (to see how the baseline performs on the target)
    y_test_rules = df_valid.iloc[idx_test][rule_target].values
    
    # Train Tuned XGBoost
    params_path = os.path.join(MODELS_DIR, "best_xgb_params.csv")
    if os.path.exists(params_path):
        best_params = pd.read_csv(params_path).iloc[0].to_dict()
    else:
        best_params = {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.05, 'use_label_encoder': False}
    
    if 'max_depth' in best_params: best_params['max_depth'] = int(best_params['max_depth'])
    if 'n_estimators' in best_params: best_params['n_estimators'] = int(best_params['n_estimators'])
    if 'min_child_weight' in best_params: best_params['min_child_weight'] = int(best_params['min_child_weight'])
    
    print("  Training final tuned XGBoost for statistical comparison...")
    model = XGBClassifier(**best_params, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred_ml = model.predict(X_test)
    
    # ---- McNemar's Test ----
    # Compares the predictions of Rule Engine vs ML Model on the test set
    # Null hypothesis: The two models have equal error rates
    print("\n" + "=" * 50)
    print("  1. McNEMAR'S TEST")
    print("=" * 50)
    
    # We evaluate both against the hybrid target
    # True if model was correct, False if wrong
    ml_correct = (y_pred_ml == y_test)
    rule_correct = (y_test_rules == y_test)
    
    # Contingency table
    #           Rule Correct | Rule Wrong
    # ML Correct     A       |     B
    # ML Wrong       C       |     D
    
    A = (ml_correct & rule_correct).sum()
    B = (ml_correct & ~rule_correct).sum()
    C = (~ml_correct & rule_correct).sum()
    D = (~ml_correct & ~rule_correct).sum()
    
    contingency = [[A, B], [C, D]]
    
    print(f"  Contingency Table:")
    print(f"                 Rule Correct    Rule Wrong")
    print(f"  ML Correct        {A:<10}      {B:<10}")
    print(f"  ML Wrong          {C:<10}      {D:<10}")
    
    result = mcnemar(contingency, exact=False, correction=True)
    
    print(f"\n  McNemar's Statistic: {result.statistic:.4f}")
    print(f"  P-value: {result.pvalue:.4e}")
    
    alpha = 0.05
    if result.pvalue < alpha:
        print("  ✓ Significant Difference: Reject Null Hypothesis")
        if B > C:
            print("  ✓ ML Model is significantly BETTER than Rule Baseline")
        else:
            print("  ✗ ML Model is significantly WORSE than Rule Baseline")
    else:
        print("  ~ No Significant Difference: Fail to Reject Null Hypothesis")
        
    # ---- Bootstrap Confidence Intervals ----
    print("\n" + "=" * 50)
    print("  2. BOOTSTRAP CONFIDENCE INTERVALS (n=1000)")
    print("=" * 50)
    
    print("  Bootstrapping ML Model metrics...")
    ml_boot = get_bootstrap_metrics(y_test, y_pred_ml)
    
    print("  Bootstrapping Rule Baseline metrics...")
    rule_boot = get_bootstrap_metrics(y_test, y_test_rules)
    
    print("\n  F1 Score 95% Confidence Intervals:")
    print(f"    ML Model:      {ml_boot['F1_mean']:.4f} [{ml_boot['F1_ci_lower']:.4f} - {ml_boot['F1_ci_upper']:.4f}]")
    print(f"    Rule Baseline: {rule_boot['F1_mean']:.4f} [{rule_boot['F1_ci_lower']:.4f} - {rule_boot['F1_ci_upper']:.4f}]")
    
    # Do intervals overlap?
    overlap = (ml_boot['F1_ci_lower'] <= rule_boot['F1_ci_upper']) and (rule_boot['F1_ci_lower'] <= ml_boot['F1_ci_upper'])
    if overlap:
        print("    -> Intervals overlap. Differences might be marginal.")
    else:
        print("    -> Intervals DO NOT overlap. Difference is highly stable and significant.")
    
    # ---- Visualization ----
    print("\n  Generating visualizations...")
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Statistical Comparison: ML vs Rules', fontsize=16, fontweight='bold', y=1.02)
    
    # Boxplot of bootstrapped F1
    data = [rule_boot['F1_dist'], ml_boot['F1_dist']]
    axes[0].boxplot(data, patch_artist=True,
                   boxprops=dict(facecolor='#2196F3', alpha=0.7),
                   medianprops=dict(color='red', linewidth=2))
    axes[0].set_xticklabels(['Rule Baseline', 'Tuned ML Model'])
    axes[0].set_ylabel('Bootstrapped F1 Score')
    axes[0].set_title('Bootstrap Distributions (n=1000)')
    axes[0].grid(True, linestyle='--', alpha=0.6)
    
    # McNemar's Contingency visualization
    import seaborn as sns
    sns.heatmap(contingency, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                xticklabels=['Rule Correct', 'Rule Wrong'],
                yticklabels=['ML Correct', 'ML Wrong'])
    axes[1].set_title(f"McNemar's Test (p = {result.pvalue:.1e})")
    
    plt.tight_layout()
    save_figure(fig, 'statistical_tests.png', 'model_comparison')
    plt.close(fig)
    
    phase_complete(11, "Statistical Tests")


if __name__ == "__main__":
    main()
