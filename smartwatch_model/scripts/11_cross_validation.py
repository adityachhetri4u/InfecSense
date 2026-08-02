"""
Phase 10: Cross Validation
===========================
Evaluates the tuned XGBoost model using k-fold cross-validation
to ensure performance robustness and stability across different data splits.

Run: python -m scripts.11_cross_validation
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, save_figure, 
                        ensure_dirs, DATA_PROCESSED, MODELS_DIR)
from src.feature_engineering import get_feature_columns


def main():
    phase_header(10, "Cross Validation (Robustness Check)")
    ensure_dirs()
    
    # Load dataset with final labels
    path = os.path.join(DATA_PROCESSED, "data_final_labeled.csv")
    if not os.path.exists(path):
        print(f"  ⚠ Error: {path} not found. Run Phase 8 first.")
        return
        
    df = pd.read_csv(path)
    print(f"  Loaded dataset: {df.shape[0]:,} rows\n")
    
    # Load best params
    params_path = os.path.join(MODELS_DIR, "best_xgb_params.csv")
    if os.path.exists(params_path):
        best_params = pd.read_csv(params_path).iloc[0].to_dict()
        print(f"  Loaded best hyperparameters from tuning.")
    else:
        print(f"  ⚠ Warning: Best params not found, using defaults.")
        best_params = {
            'n_estimators': 200, 
            'max_depth': 5, 
            'learning_rate': 0.05,
            'use_label_encoder': False, 
            'eval_metric': 'logloss'
        }
    
    # Convert types correctly for XGBoost
    if 'max_depth' in best_params: best_params['max_depth'] = int(best_params['max_depth'])
    if 'n_estimators' in best_params: best_params['n_estimators'] = int(best_params['n_estimators'])
    if 'min_child_weight' in best_params: best_params['min_child_weight'] = int(best_params['min_child_weight'])
    
    # Features and Target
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
    
    # K-Fold Setup
    n_splits = 10
    print(f"\n  Starting {n_splits}-Fold Cross Validation...")
    
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    metrics = {'Accuracy': [], 'Precision': [], 'Recall': [], 'F1': [], 'ROC_AUC': []}
    
    fig, ax = plt.subplots(figsize=(10, 8))
    tprs = []
    aucs = []
    mean_fpr = np.linspace(0, 1, 100)
    
    from tqdm import tqdm
    for i, (train_idx, test_idx) in enumerate(tqdm(cv.split(X, y), total=n_splits, desc="  CV Folds")):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        model = XGBClassifier(**best_params, random_state=42)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        metrics['Accuracy'].append(accuracy_score(y_test, y_pred))
        metrics['Precision'].append(precision_score(y_test, y_pred, zero_division=0))
        metrics['Recall'].append(recall_score(y_test, y_pred, zero_division=0))
        metrics['F1'].append(f1_score(y_test, y_pred, zero_division=0))
        
        try:
            auc_score = roc_auc_score(y_test, y_prob)
            metrics['ROC_AUC'].append(auc_score)
            
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            tprs.append(np.interp(mean_fpr, fpr, tpr))
            tprs[-1][0] = 0.0
            roc_auc = auc(fpr, tpr)
            aucs.append(roc_auc)
            ax.plot(fpr, tpr, lw=1, alpha=0.3, label=f'ROC fold {i+1} (AUC = {roc_auc:.3f})')
        except:
            pass
    
    print("\n" + "=" * 50)
    print(f"  {n_splits}-FOLD CV RESULTS")
    print("=" * 50)
    for m, vals in metrics.items():
        if len(vals) > 0:
            print(f"  {m:<10}: {np.mean(vals):.4f} (± {np.std(vals):.4f})")
    
    # Plot Mean ROC
    if tprs:
        ax.plot([0, 1], [0, 1], linestyle='--', lw=2, color='r', label='Chance', alpha=.8)
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = auc(mean_fpr, mean_tpr)
        std_auc = np.std(aucs)
        ax.plot(mean_fpr, mean_tpr, color='b',
                label=f'Mean ROC (AUC = {mean_auc:.3f} $\\pm$ {std_auc:.3f})',
                lw=2, alpha=.8)
        
        std_tpr = np.std(tprs, axis=0)
        tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
        tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
        ax.fill_between(mean_fpr, tprs_lower, tprs_upper, color='grey', alpha=.2,
                        label=r'$\pm$ 1 std. dev.')
        
        ax.set(xlim=[-0.05, 1.05], ylim=[-0.05, 1.05],
               title=f"{n_splits}-Fold Cross Validation ROC Curve")
        ax.legend(loc="lower right")
        
        save_figure(fig, 'cv_roc_curve.png', 'model_comparison')
    
    plt.close(fig)
    
    # Save metrics
    cv_results = pd.DataFrame(metrics)
    output_path = os.path.join(MODELS_DIR, "cv_results.csv")
    cv_results.to_csv(output_path, index=False)
    print(f"\n  → Saved detailed CV results: {output_path}")
    
    phase_complete(10, "Cross Validation")


if __name__ == "__main__":
    main()
