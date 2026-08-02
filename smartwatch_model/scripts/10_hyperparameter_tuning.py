"""
Phase 9: Hyperparameter Optimization
=====================================
Uses Optuna to perform Bayesian hyperparameter optimization on the best 
candidate model (XGBoost) using the Hybrid consensus labels.

Run: python -m scripts.10_hyperparameter_tuning
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import optuna
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, save_figure, 
                        ensure_dirs, DATA_PROCESSED, MODELS_DIR)
from src.feature_engineering import get_feature_columns


def objective(trial, X, y):
    """Optuna objective function for XGBoost tuning."""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500, step=50),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'gamma': trial.suggest_float('gamma', 0, 5.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'use_label_encoder': False,
        'eval_metric': 'logloss',
        'random_state': 42,
        'n_jobs': -1
    }
    
    model = XGBClassifier(**params)
    
    # 5-fold CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring='f1', n_jobs=-1)
    
    return np.mean(scores)


def main():
    phase_header(9, "Hyperparameter Optimization")
    ensure_dirs()
    
    # Load dataset with final labels
    path = os.path.join(DATA_PROCESSED, "data_final_labeled.csv")
    if not os.path.exists(path):
        print(f"  ⚠ Error: {path} not found. Run Phase 8 first.")
        return
        
    df = pd.read_csv(path)
    print(f"  Loaded dataset: {df.shape[0]:,} rows\n")
    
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
    
    print(f"  Features ({len(features)}): {features}")
    print(f"  Target: {target} (Positive rate: {y.mean():.2%})\n")
    
    # Optuna study
    print("  Starting Optuna Hyperparameter Search (Bayesian Optimization)...")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize', study_name="XGBoost_Tuning")
    
    # Optimize
    n_trials = 30  # Keep it manageable for research demo
    
    from tqdm import tqdm
    # Use a custom callback for tqdm
    with tqdm(total=n_trials, desc="  Tuning Trials") as pbar:
        def callback(study, trial):
            pbar.update(1)
            
        study.optimize(lambda trial: objective(trial, X, y), 
                       n_trials=n_trials, callbacks=[callback])
    
    print("\n  Optimization Finished!")
    print(f"  Best F1 Score: {study.best_value:.4f}")
    print(f"  Best Parameters:")
    for k, v in study.best_params.items():
        print(f"    {k}: {v}")
    
    # Save best parameters to CSV
    best_params_df = pd.DataFrame([study.best_params])
    output_path = os.path.join(MODELS_DIR, "best_xgb_params.csv")
    best_params_df.to_csv(output_path, index=False)
    print(f"\n  → Saved best parameters: {output_path}")
    
    # ---- Visualizations ----
    print("\n  Generating visualizations...")
    
    try:
        fig1 = optuna.visualization.matplotlib.plot_optimization_history(study)
        fig1.set_size_inches(10, 6)
        fig1.suptitle("Optimization History", fontsize=14, fontweight='bold', y=1.02)
        save_figure(fig1.figure, 'optuna_history.png', 'model_comparison')
        plt.close(fig1.figure)
        
        fig2 = optuna.visualization.matplotlib.plot_param_importances(study)
        fig2.set_size_inches(10, 6)
        fig2.suptitle("Hyperparameter Importances", fontsize=14, fontweight='bold', y=1.02)
        save_figure(fig2.figure, 'optuna_param_importance.png', 'model_comparison')
        plt.close(fig2.figure)
    except Exception as e:
        print(f"  ⚠ Failed to generate Optuna plots: {e}")
    
    phase_complete(9, "Hyperparameter Optimization")


if __name__ == "__main__":
    main()
