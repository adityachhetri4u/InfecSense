"""
Phase 13: Ablation Study
=========================
Systematically removes groups of features to determine their contribution
to the final model's predictive performance.

Hypothesis A1: Removing engineered features significantly degrades performance.
Hypothesis A2: Heart rate is the most critical physiological signal.

Run: python -m scripts.14_ablation_study
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, save_figure, save_results_csv,
                        ensure_dirs, DATA_PROCESSED, MODELS_DIR)
from src.feature_engineering import get_feature_columns
from tqdm import tqdm


def main():
    phase_header(13, "Ablation Study")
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
    
    all_features = get_feature_columns(df, include_engineered=True)
    exclude = ['Rule_Risk_Score', 'Rule_Binary_Label', 'Rule_HR_Flag',
               'Rule_SpO2_Flag', 'Rule_Sleep_Flag', 'Rule_Steps_Flag',
               'Rule_Stress_Flag', 'Combined_Flag_Score', 
               'Hybrid_Union_Label', 'Hybrid_Intersection_Label',
               'Final_Target_Label']
    exclude += [c for c in df.columns if c.startswith('Unsupervised_')]
    
    base_features = [c for c in all_features if c not in exclude]
    df_valid = df.dropna(subset=base_features + [target])
    
    # Define feature groups
    feature_groups = {
        'All Features': [],
        'No Heart Rate': [c for c in base_features if 'HR' in c or 'Heart' in c],
        'No Sleep': [c for c in base_features if 'Sleep' in c],
        'No SpO2': [c for c in base_features if 'SpO2' in c or 'Oxygen' in c],
        'No Stress': [c for c in base_features if 'Stress' in c],
        'No Activity': [c for c in base_features if 'Activity' in c or 'Step' in c],
        'No Engineered': [c for c in base_features if c not in 
                          ['Heart Rate (BPM)', 'Blood Oxygen Level (%)', 'Step Count', 
                           'Sleep Duration (hours)', 'Stress Level', 'Activity_Level_Encoded']],
        'Raw Only': [c for c in base_features if c not in 
                     ['Heart Rate (BPM)', 'Blood Oxygen Level (%)', 'Step Count', 
                      'Sleep Duration (hours)', 'Stress Level', 'Activity_Level_Encoded']]
    }
    
    # Load Best Params
    params_path = os.path.join(MODELS_DIR, "best_xgb_params.csv")
    if os.path.exists(params_path):
        best_params = pd.read_csv(params_path).iloc[0].to_dict()
    else:
        best_params = {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.05, 'use_label_encoder': False}
    
    if 'max_depth' in best_params: best_params['max_depth'] = int(best_params['max_depth'])
    if 'n_estimators' in best_params: best_params['n_estimators'] = int(best_params['n_estimators'])
    if 'min_child_weight' in best_params: best_params['min_child_weight'] = int(best_params['min_child_weight'])
    
    # Run Ablation
    print("  Running 5-Fold CV for each ablation group...\n")
    results = []
    
    baseline_f1 = None
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for group_name, features_to_remove in tqdm(feature_groups.items(), desc="  Ablation Groups"):
        current_features = [f for f in base_features if f not in features_to_remove]
        
        if not current_features:
            continue
            
        X = df_valid[current_features].values
        y = df_valid[target].values
        
        model = XGBClassifier(**best_params, random_state=42)
        scores = cross_val_score(model, X, y, cv=cv, scoring='f1', n_jobs=-1)
        mean_f1 = np.mean(scores)
        
        if group_name == 'All Features':
            baseline_f1 = mean_f1
            drop = 0.0
        else:
            drop = baseline_f1 - mean_f1
            
        results.append({
            'Configuration': group_name,
            'Features_Count': len(current_features),
            'Mean_F1': mean_f1,
            'F1_Drop': drop,
            'Pct_Drop': (drop / baseline_f1) * 100 if baseline_f1 else 0
        })
        
    # Sort and save
    results_df = pd.DataFrame(results).sort_values('F1_Drop', ascending=False)
    
    print("\n" + "=" * 60)
    print("  ABLATION STUDY RESULTS")
    print("=" * 60)
    print(f"  {'Configuration':<20} | {'F1 Score':<10} | {'Drop':<10} | {'% Drop':<10}")
    print("-" * 60)
    for _, row in results_df.iterrows():
        print(f"  {row['Configuration']:<20} | {row['Mean_F1']:.4f}     | {row['F1_Drop']:.4f}     | {row['Pct_Drop']:.2f}%")
        
    output_path = os.path.join(RESULTS_MODELS, "ablation_study.csv")
    if not os.path.exists(RESULTS_MODELS):
        os.makedirs(RESULTS_MODELS, exist_ok=True)
    results_df.to_csv(output_path, index=False)
    
    # Visualization
    fig, ax = plt.subplots(figsize=(10, 6))
    
    plot_df = results_df[results_df['Configuration'] != 'All Features']
    
    bars = ax.bar(plot_df['Configuration'], plot_df['F1_Drop'], color='#FF5722', alpha=0.8)
    ax.set_ylabel('Absolute Drop in F1 Score')
    ax.set_title('Ablation Study: Impact of Feature Groups')
    plt.xticks(rotation=45, ha='right')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.002,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    save_figure(fig, 'ablation_study.png', 'ablation')
    plt.close(fig)
    
    # Conclusion
    print("\n  Hypotheses Verification:")
    eng_drop = results_df[results_df['Configuration'] == 'No Engineered']['F1_Drop'].values[0]
    hr_drop = results_df[results_df['Configuration'] == 'No Heart Rate']['F1_Drop'].values[0]
    max_drop = results_df[results_df['Configuration'] != 'All Features']['F1_Drop'].max()
    
    if eng_drop > 0.01:
        print("  ✓ Hypothesis A1 SUPPORTED: Removing engineered features degrades F1.")
    else:
        print("  ✗ Hypothesis A1 NOT SUPPORTED: Engineered features have minimal impact.")
        
    if hr_drop == max_drop:
        print("  ✓ Hypothesis A2 SUPPORTED: Heart rate is the most critical signal.")
    else:
        print("  ✗ Hypothesis A2 NOT SUPPORTED: Another feature group is more critical.")
    
    phase_complete(13, "Ablation Study")


if __name__ == "__main__":
    from src.utils import RESULTS_TABLES
    # Re-map RESULTS_MODELS since I didn't export it in utils.py
    RESULTS_MODELS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "tables")
    main()
