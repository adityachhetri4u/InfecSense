"""
Phase 3: Preprocessing Experiments
====================================
Systematically compares different preprocessing strategies:
  - Missing value imputation (Drop, Mean, Median, KNN)
  - Outlier handling (None, IQR, Z-score, Isolation Forest)
  - Feature scaling (None, MinMax, Standard, Robust)

Each experiment trains a baseline Random Forest and evaluates on a held-out set.

Run: python -m scripts.04_preprocessing_experiments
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
from src.preprocessing import (impute_drop, impute_mean, impute_median, impute_knn,
                                outliers_none, outliers_iqr, outliers_zscore,
                                outliers_isolation_forest, get_scaler, encode_activity_level)
from src.rule_engine import RuleBasedRiskEngine
from src.evaluation import evaluate_model


# Columns used as ML features
NUMERIC_FEATURES = ['Heart Rate (BPM)', 'Blood Oxygen Level (%)',
                     'Step Count', 'Sleep Duration (hours)', 'Stress Level']


def load_cleaned_data():
    """Load the cleaned dataset from Phase 2."""
    path = os.path.join(DATA_PROCESSED, "cleaned_data.csv")
    df = pd.read_csv(path)
    print(f"  Loaded cleaned data: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def generate_labels(df):
    """Generate rule-based labels for baseline evaluation."""
    engine = RuleBasedRiskEngine()
    engine.fit(df)
    df = engine.score(df)
    return df, engine


def run_imputation_experiment(df):
    """
    Experiment 3A: Compare imputation strategies.
    """
    print("\n" + "=" * 70)
    print("  EXPERIMENT 3A: MISSING VALUE IMPUTATION")
    print("=" * 70)
    
    # Generate labels first (before imputation, using available data)
    df_labeled, engine = generate_labels(df)
    
    strategies = {
        'Drop Rows': lambda d, cols: (impute_drop(d, cols), None),
        'Mean Imputation': lambda d, cols: impute_mean(d, cols),
        'Median Imputation': lambda d, cols: impute_median(d, cols),
        'KNN Imputation (k=5)': lambda d, cols: impute_knn(d, cols, n_neighbors=5),
    }
    
    results = []
    
    for name, strategy_fn in tqdm(strategies.items(), desc="  Imputation strategies",
                                    unit="strategy", bar_format='{l_bar}{bar:25}{r_bar}'):
        try:
            result = strategy_fn(df_labeled.copy(), NUMERIC_FEATURES)
            if isinstance(result, tuple):
                df_imp = result[0]
            else:
                df_imp = result
            
            # Ensure we have labels
            if 'Rule_Binary_Label' not in df_imp.columns:
                df_imp, _ = generate_labels(df_imp)
            
            # Prepare features
            feature_cols = [c for c in NUMERIC_FEATURES if c in df_imp.columns]
            if 'Activity_Level_Encoded' in df_imp.columns:
                feature_cols.append('Activity_Level_Encoded')
            
            # Drop remaining NaN
            df_valid = df_imp.dropna(subset=feature_cols + ['Rule_Binary_Label'])
            
            if len(df_valid) < 100:
                print(f"  ⚠ {name}: Too few valid rows ({len(df_valid)}), skipping")
                continue
            
            X = df_valid[feature_cols].values
            y = df_valid['Rule_Binary_Label'].values
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X_train, y_train)
            
            metrics = evaluate_model(model, X_test, y_test, name)
            metrics['N_Samples'] = len(df_valid)
            results.append(metrics)
            
        except Exception as e:
            print(f"  ⚠ {name} failed: {e}")
    
    if results:
        print_metrics_table(results, "Imputation Strategy Comparison")
        save_results_csv(results, "imputation_comparison.csv")
    
    return results


def run_outlier_experiment(df):
    """
    Experiment 3B: Compare outlier handling strategies.
    """
    print("\n" + "=" * 70)
    print("  EXPERIMENT 3B: OUTLIER HANDLING")
    print("=" * 70)
    
    # First impute missing values (use median — generally safe)
    from src.preprocessing import impute_median
    df_imp, _ = impute_median(df.copy(), NUMERIC_FEATURES)
    
    # Generate labels
    df_labeled, engine = generate_labels(df_imp)
    
    strategies = {
        'No Removal': outliers_none,
        'IQR (1.5x)': outliers_iqr,
        'Z-score (|z|>3)': outliers_zscore,
        'Isolation Forest': outliers_isolation_forest,
    }
    
    results = []
    
    for name, strategy_fn in tqdm(strategies.items(), desc="  Outlier strategies",
                                    unit="strategy", bar_format='{l_bar}{bar:25}{r_bar}'):
        try:
            df_out, removed_info = strategy_fn(df_labeled.copy(), NUMERIC_FEATURES)
            
            feature_cols = [c for c in NUMERIC_FEATURES if c in df_out.columns]
            if 'Activity_Level_Encoded' in df_out.columns:
                feature_cols.append('Activity_Level_Encoded')
            
            df_valid = df_out.dropna(subset=feature_cols + ['Rule_Binary_Label'])
            
            if len(df_valid) < 100:
                print(f"  ⚠ {name}: Too few valid rows ({len(df_valid)}), skipping")
                continue
            
            X = df_valid[feature_cols].values
            y = df_valid['Rule_Binary_Label'].values
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X_train, y_train)
            
            metrics = evaluate_model(model, X_test, y_test, name)
            metrics['N_Samples'] = len(df_valid)
            results.append(metrics)
            
        except Exception as e:
            print(f"  ⚠ {name} failed: {e}")
    
    if results:
        print_metrics_table(results, "Outlier Handling Comparison")
        save_results_csv(results, "outlier_comparison.csv")
    
    return results


def run_scaling_experiment(df):
    """
    Experiment 3C: Compare feature scaling strategies.
    Tests on Logistic Regression (scaling-sensitive) and SVM.
    """
    print("\n" + "=" * 70)
    print("  EXPERIMENT 3C: FEATURE SCALING")
    print("=" * 70)
    
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from src.preprocessing import impute_median
    
    # Prepare data
    df_imp, _ = impute_median(df.copy(), NUMERIC_FEATURES)
    df_labeled, _ = generate_labels(df_imp)
    
    feature_cols = [c for c in NUMERIC_FEATURES if c in df_labeled.columns]
    if 'Activity_Level_Encoded' in df_labeled.columns:
        feature_cols.append('Activity_Level_Encoded')
    
    df_valid = df_labeled.dropna(subset=feature_cols + ['Rule_Binary_Label'])
    X = df_valid[feature_cols].values
    y = df_valid['Rule_Binary_Label'].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaling_methods = ['none', 'minmax', 'standard', 'robust']
    
    results = []
    
    for method in tqdm(scaling_methods, desc="  Scaling methods",
                       unit="method", bar_format='{l_bar}{bar:25}{r_bar}'):
        try:
            scaler = get_scaler(method)
            
            if scaler is not None:
                X_tr_scaled = scaler.fit_transform(X_train)
                X_te_scaled = scaler.transform(X_test)
            else:
                X_tr_scaled = X_train.copy()
                X_te_scaled = X_test.copy()
            
            # Test with Logistic Regression
            lr = LogisticRegression(max_iter=1000, random_state=42)
            lr.fit(X_tr_scaled, y_train)
            lr_metrics = evaluate_model(lr, X_te_scaled, y_test, f"LR + {method}")
            results.append(lr_metrics)
            
            # Test with SVM
            svm = SVC(kernel='rbf', probability=True, random_state=42)
            svm.fit(X_tr_scaled, y_train)
            svm_metrics = evaluate_model(svm, X_te_scaled, y_test, f"SVM + {method}")
            results.append(svm_metrics)
            
        except Exception as e:
            print(f"  ⚠ {method} failed: {e}")
    
    if results:
        print_metrics_table(results, "Feature Scaling Comparison")
        save_results_csv(results, "scaling_comparison.csv")
    
    return results


def plot_experiment_results(imp_results, out_results, scale_results):
    """Generate comparison plots for all preprocessing experiments."""
    print("\n  Generating comparison plots...")
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle('Preprocessing Experiment Results', fontsize=16, fontweight='bold', y=1.02)
    
    # Plot 1: Imputation
    if imp_results:
        names = [r['Model'] for r in imp_results]
        f1s = [r['F1'] for r in imp_results]
        colors = ['#2196F3', '#FF5722', '#4CAF50', '#FFC107']
        axes[0].barh(names, f1s, color=colors[:len(names)], alpha=0.8)
        axes[0].set_xlabel('F1 Score')
        axes[0].set_title('Imputation Strategies')
        axes[0].set_xlim(0, 1)
        for i, v in enumerate(f1s):
            axes[0].text(v + 0.01, i, f'{v:.3f}', va='center')
    
    # Plot 2: Outlier handling
    if out_results:
        names = [r['Model'] for r in out_results]
        f1s = [r['F1'] for r in out_results]
        colors = ['#2196F3', '#FF5722', '#4CAF50', '#FFC107']
        axes[1].barh(names, f1s, color=colors[:len(names)], alpha=0.8)
        axes[1].set_xlabel('F1 Score')
        axes[1].set_title('Outlier Handling')
        axes[1].set_xlim(0, 1)
        for i, v in enumerate(f1s):
            axes[1].text(v + 0.01, i, f'{v:.3f}', va='center')
    
    # Plot 3: Scaling
    if scale_results:
        names = [r['Model'] for r in scale_results]
        f1s = [r['F1'] for r in scale_results]
        colors = ['#2196F3', '#FF5722'] * 4  # Alternating LR/SVM
        axes[2].barh(names, f1s, color=colors[:len(names)], alpha=0.8)
        axes[2].set_xlabel('F1 Score')
        axes[2].set_title('Feature Scaling')
        axes[2].set_xlim(0, 1)
        for i, v in enumerate(f1s):
            axes[2].text(v + 0.01, i, f'{v:.3f}', va='center')
    
    plt.tight_layout()
    save_figure(fig, 'preprocessing_experiments.png', 'preprocessing')
    plt.close(fig)


def main():
    phase_header(3, "Preprocessing Experiments")
    ensure_dirs()
    
    # Load cleaned data
    df = load_cleaned_data()
    
    # Run all experiments
    imp_results = run_imputation_experiment(df)
    out_results = run_outlier_experiment(df)
    scale_results = run_scaling_experiment(df)
    
    # Plot results
    plot_experiment_results(imp_results, out_results, scale_results)
    
    # Summary
    print("\n" + "=" * 70)
    print("  PREPROCESSING EXPERIMENTS SUMMARY")
    print("=" * 70)
    
    if imp_results:
        best_imp = max(imp_results, key=lambda x: x['F1'])
        print(f"\n  Best Imputation: {best_imp['Model']} (F1={best_imp['F1']:.4f})")
    
    if out_results:
        best_out = max(out_results, key=lambda x: x['F1'])
        print(f"  Best Outlier Handling: {best_out['Model']} (F1={best_out['F1']:.4f})")
    
    if scale_results:
        best_scale = max(scale_results, key=lambda x: x['F1'])
        print(f"  Best Scaling: {best_scale['Model']} (F1={best_scale['F1']:.4f})")
    
    phase_complete(3, "Preprocessing Experiments")


if __name__ == "__main__":
    main()
