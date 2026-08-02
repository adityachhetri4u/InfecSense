"""
Phase 6: Supervised Models
==========================
Trains and compares various traditional and ensemble machine learning models
using the engineered dataset and rule-based proxy labels.

Hypothesis E2: Ensemble models outperform traditional ML models.

Run: python -m scripts.07_supervised_models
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

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, print_metrics_table,
                        save_results_csv, save_figure, ensure_dirs, DATA_PROCESSED)
from src.evaluation import evaluate_model_timed
from src.models import get_all_supervised_models
from src.feature_engineering import get_feature_columns
from src.preprocessing import get_scaler
from tqdm import tqdm


def main():
    phase_header(6, "Supervised Models Comparison")
    ensure_dirs()
    
    # Load engineered data
    path = os.path.join(DATA_PROCESSED, "engineered_features.csv")
    df = pd.read_csv(path)
    print(f"  Loaded engineered data: {df.shape[0]:,} rows × {df.shape[1]} columns\n")
    
    # Prepare features and target
    all_features = get_feature_columns(df, include_engineered=True)
    exclude = ['Rule_Risk_Score', 'Rule_Binary_Label', 'Rule_HR_Flag',
               'Rule_SpO2_Flag', 'Rule_Sleep_Flag', 'Rule_Steps_Flag',
               'Rule_Stress_Flag']
    features = [c for c in all_features if c not in exclude]
    target = 'Rule_Binary_Label'
    
    df_valid = df.dropna(subset=features + [target])
    
    X = df_valid[features].values
    y = df_valid[target].values
    
    print(f"  Features ({len(features)}): {features}")
    print(f"  Target: {target}")
    print(f"  Valid rows: {len(df_valid)}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale data (beneficial for distance-based and linear models)
    scaler = get_scaler('standard')
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Get models
    models = get_all_supervised_models(random_state=42)
    
    results = []
    
    print("\n  Training and evaluating models...")
    for name, model in tqdm(models.items(), desc="  Models", unit="model"):
        try:
            # Tree-based models can use unscaled data, but for simplicity we'll use 
            # scaled data for all (doesn't hurt trees, helps others)
            
            metrics, _ = evaluate_model_timed(
                model=model, 
                X_train=X_train_scaled, 
                y_train=y_train, 
                X_test=X_test_scaled, 
                y_test=y_test, 
                model_name=name
            )
            
            # Determine type
            if name in ['Logistic Regression', 'Decision Tree', 'KNN', 'Naive Bayes', 'SVM']:
                metrics['Type'] = 'Traditional'
            else:
                metrics['Type'] = 'Ensemble'
                
            results.append(metrics)
        except Exception as e:
            print(f"\n  ⚠ Failed to train {name}: {e}")
    
    # Sort results by F1 score
    results_sorted = sorted(results, key=lambda x: x['F1'], reverse=True)
    
    print_metrics_table(results_sorted, "Supervised Models Comparison")
    save_results_csv(results_sorted, "supervised_models.csv")
    
    # ---- Visualization ----
    print("  Generating comparison plots...")
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Model Comparison (Supervised on Rule-based Labels)', fontsize=16, fontweight='bold', y=1.02)
    
    # Plot 1: F1 Score comparison
    names = [r['Model'] for r in results_sorted]
    f1s = [r['F1'] for r in results_sorted]
    types = [r['Type'] for r in results_sorted]
    
    # Color by type
    colors = ['#FF5722' if t == 'Ensemble' else '#2196F3' for t in types]
    
    bars = axes[0].barh(names[::-1], f1s[::-1], color=colors[::-1], alpha=0.8)
    axes[0].set_xlabel('F1 Score')
    axes[0].set_title('F1 Score by Model\n(Red=Ensemble, Blue=Traditional)')
    axes[0].set_xlim(0, 1.1)
    
    for bar in bars:
        axes[0].text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                    f'{bar.get_width():.3f}', va='center', fontsize=9)
    
    # Plot 2: Training Time vs F1 Score
    times = [r['Train_Time'] for r in results_sorted]
    
    for i, name in enumerate(names):
        c = '#FF5722' if types[i] == 'Ensemble' else '#2196F3'
        axes[1].scatter(times[i], f1s[i], s=100, c=c, alpha=0.7, edgecolors='white', zorder=5)
        axes[1].text(times[i] * 1.05, f1s[i], name, fontsize=8, va='center')
    
    axes[1].set_xscale('log')
    axes[1].set_xlabel('Training Time (seconds, log scale)')
    axes[1].set_ylabel('F1 Score')
    axes[1].set_title('Efficiency: Performance vs. Training Time')
    axes[1].grid(True, linestyle='--', alpha=0.7, zorder=0)
    
    plt.tight_layout()
    save_figure(fig, 'model_comparison.png', 'model_comparison')
    plt.close(fig)
    
    # ---- Conclusion for Hypothesis E2 ----
    print("\n  Hypothesis E2 Result:")
    best_ensemble = max([r for r in results if r['Type'] == 'Ensemble'], key=lambda x: x['F1'])
    best_traditional = max([r for r in results if r['Type'] == 'Traditional'], key=lambda x: x['F1'])
    
    print(f"  Best Ensemble:    {best_ensemble['Model']} (F1 = {best_ensemble['F1']:.4f})")
    print(f"  Best Traditional: {best_traditional['Model']} (F1 = {best_traditional['F1']:.4f})")
    
    f1_diff = best_ensemble['F1'] - best_traditional['F1']
    if f1_diff > 0.01:
        print(f"  ✓ SUPPORTED: Ensembles outperform traditional models by {f1_diff:.4f} F1")
    elif f1_diff > -0.01:
        print(f"  ~ INCONCLUSIVE: Difference ({f1_diff:.4f}) is marginal")
    else:
        print(f"  ✗ NOT SUPPORTED: Traditional models outperformed ensembles by {abs(f1_diff):.4f} F1")
    
    phase_complete(6, "Supervised Models Comparison")


if __name__ == "__main__":
    main()
