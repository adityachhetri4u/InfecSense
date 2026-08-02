"""
Phase 16: Robustness Testing
=============================
Tests the model's robustness against data noise and sensor drift by
simulating Gaussian noise injected into the test set features.

Run: python -m scripts.17_robustness_testing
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
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
from tqdm import tqdm

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, save_figure, 
                        ensure_dirs, DATA_PROCESSED, MODELS_DIR)
from src.feature_engineering import get_feature_columns


def add_gaussian_noise(X, noise_level):
    """Add Gaussian noise to the dataset. noise_level is a percentage of std."""
    X_noisy = X.copy()
    std_devs = np.std(X, axis=0)
    noise = np.random.normal(0, std_devs * noise_level, X.shape)
    return X_noisy + noise


def main():
    phase_header(16, "Robustness Testing")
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
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Load Best Params
    params_path = os.path.join(MODELS_DIR, "best_xgb_params.csv")
    if os.path.exists(params_path):
        best_params = pd.read_csv(params_path).iloc[0].to_dict()
    else:
        best_params = {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.05, 'use_label_encoder': False}
    
    if 'max_depth' in best_params: best_params['max_depth'] = int(best_params['max_depth'])
    if 'n_estimators' in best_params: best_params['n_estimators'] = int(best_params['n_estimators'])
    if 'min_child_weight' in best_params: best_params['min_child_weight'] = int(best_params['min_child_weight'])
    
    print("  Training base model...")
    model = XGBClassifier(**best_params, random_state=42)
    model.fit(X_train, y_train)
    
    base_f1 = f1_score(y_test, model.predict(X_test), zero_division=0)
    print(f"  Baseline F1 Score (Clean Data): {base_f1:.4f}")
    
    # Noise injection loop
    noise_levels = np.linspace(0.01, 0.5, 20) # 1% to 50% std noise
    robustness_results = []
    
    print("  Evaluating robustness against Gaussian noise...")
    for noise in tqdm(noise_levels, desc="  Noise Levels"):
        f1_scores = []
        for _ in range(10): # Average over 10 random noise injections
            X_test_noisy = add_gaussian_noise(X_test, noise)
            y_pred = model.predict(X_test_noisy)
            f1_scores.append(f1_score(y_test, y_pred, zero_division=0))
            
        robustness_results.append({
            'Noise_Level': noise,
            'F1_Mean': np.mean(f1_scores),
            'F1_Std': np.std(f1_scores)
        })
        
    res_df = pd.DataFrame(robustness_results)
    
    print("\n  Generating Robustness Plot...")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(res_df['Noise_Level'], res_df['F1_Mean'], 'b-', marker='o', label='Mean F1 Score')
    ax.fill_between(res_df['Noise_Level'], 
                    res_df['F1_Mean'] - res_df['F1_Std'], 
                    res_df['F1_Mean'] + res_df['F1_Std'], 
                    color='b', alpha=0.2, label='$\pm$ 1 Std Dev')
    
    ax.axhline(y=base_f1, color='r', linestyle='--', label=f'Baseline F1 ({base_f1:.3f})')
    
    ax.set_title('Model Robustness to Simulated Sensor Noise')
    ax.set_xlabel('Noise Level (Fraction of Feature Std Dev)')
    ax.set_ylabel('F1 Score')
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(loc='lower left')
    
    plt.tight_layout()
    save_figure(fig, 'robustness_curve.png', 'robustness')
    plt.close(fig)
    
    # Identify degradation points
    drop_10_idx = res_df[res_df['F1_Mean'] < base_f1 * 0.9]
    if not drop_10_idx.empty:
        critical_noise = drop_10_idx.iloc[0]['Noise_Level']
        print(f"  -> Model F1 drops below 90% of baseline at ~{critical_noise*100:.1f}% noise level.")
    else:
        print("  -> Model is highly robust; F1 does not drop below 90% of baseline even at 50% noise.")
        
    phase_complete(16, "Robustness Testing")


if __name__ == "__main__":
    main()
