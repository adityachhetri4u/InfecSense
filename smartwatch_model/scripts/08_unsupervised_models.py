"""
Phase 7: Unsupervised Anomaly Detection
=========================================
Trains unsupervised models (Isolation Forest, One-Class SVM, Local Outlier Factor)
on "healthy" data (or all data) to detect abnormal physiological states.

Hypothesis U1: Unsupervised anomaly detection captures subtle physiological deviations
without needing explicit rules.

Run: python -m scripts.08_unsupervised_models
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score
from tqdm import tqdm

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, print_metrics_table,
                        save_results_csv, save_figure, ensure_dirs, DATA_PROCESSED)
from src.preprocessing import get_scaler
from src.feature_engineering import get_feature_columns


def main():
    phase_header(7, "Unsupervised Anomaly Detection")
    ensure_dirs()
    
    # Load engineered data (which has our rule-based labels for proxy evaluation)
    path = os.path.join(DATA_PROCESSED, "engineered_features.csv")
    df = pd.read_csv(path)
    print(f"  Loaded engineered data: {df.shape[0]:,} rows\n")
    
    # We will use our rule-based labels as the "ground truth" to see how well
    # unsupervised models correlate with our domain knowledge rules.
    target = 'Rule_Binary_Label'
    all_features = get_feature_columns(df, include_engineered=True)
    exclude = ['Rule_Risk_Score', 'Rule_Binary_Label', 'Rule_HR_Flag',
               'Rule_SpO2_Flag', 'Rule_Sleep_Flag', 'Rule_Steps_Flag',
               'Rule_Stress_Flag', 'Combined_Flag_Score']
    features = [c for c in all_features if c not in exclude]
    
    df_valid = df.dropna(subset=features + [target])
    X = df_valid[features].values
    y = df_valid[target].values  # 1 = High Risk (Anomaly), 0 = Normal
    
    print(f"  Features ({len(features)}): {features}")
    
    # Scale features
    scaler = get_scaler('standard')
    X_scaled = scaler.fit_transform(X)
    
    # The expected contamination (anomaly rate) based on our rule engine
    contamination_rate = y.mean()
    print(f"  Expected Anomaly Rate (from rules): {contamination_rate:.2%}")
    
    # Models
    models = {
        'Isolation Forest': IsolationForest(
            contamination=contamination_rate, random_state=42, n_jobs=-1
        ),
        'One-Class SVM': OneClassSVM(
            nu=contamination_rate, kernel='rbf', gamma='scale'
        ),
        'Local Outlier Factor': LocalOutlierFactor(
            contamination=contamination_rate, n_neighbors=20, novelty=False, n_jobs=-1
        )
    }
    
    results = []
    predictions = {}
    
    print("\n  Training Unsupervised Models...")
    for name, model in tqdm(models.items(), desc="  Models", unit="model"):
        # Fit and predict (-1 = anomaly, 1 = normal in sklearn)
        if name == 'Local Outlier Factor':
            # LOF doesn't have a predict method for novelty=False, it returns fit_predict
            preds_raw = model.fit_predict(X_scaled)
        else:
            model.fit(X_scaled)
            preds_raw = model.predict(X_scaled)
        
        # Convert to 1 = anomaly, 0 = normal
        y_pred = (preds_raw == -1).astype(int)
        predictions[name] = y_pred
        
        # Evaluate against rule-based proxy labels
        metrics = {
            'Model': name,
            'Accuracy': accuracy_score(y, y_pred),
            'Precision': precision_score(y, y_pred, zero_division=0),
            'Recall': recall_score(y, y_pred, zero_division=0),
            'F1': f1_score(y, y_pred, zero_division=0),
            'Found_Anomalies': y_pred.sum()
        }
        results.append(metrics)
    
    results_sorted = sorted(results, key=lambda x: x['F1'], reverse=True)
    print_metrics_table(results_sorted, "Unsupervised vs Rule-Based Labels")
    save_results_csv(results_sorted, "unsupervised_models.csv")
    
    # ---- Visualization ----
    print("\n  Generating visualizations...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Unsupervised Anomaly Detection Analysis', fontsize=16, fontweight='bold', y=1.02)
    
    # F1 Score comparison
    names = [r['Model'] for r in results_sorted]
    f1s = [r['F1'] for r in results_sorted]
    axes[0].bar(names, f1s, color='#9C27B0', alpha=0.8)
    axes[0].set_ylabel('F1 Score (vs Rule Labels)')
    axes[0].set_title('Agreement with Domain Knowledge (Rules)')
    axes[0].set_ylim(0, 1.0)
    for i, v in enumerate(f1s):
        axes[0].text(i, v + 0.02, f'{v:.3f}', ha='center')
    
    # Confusion Matrix for best model
    best_name = results_sorted[0]['Model']
    best_preds = predictions[best_name]
    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    cm = confusion_matrix(y, best_preds)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', ax=axes[1],
                xticklabels=['Predicted Normal', 'Predicted Anomaly'],
                yticklabels=['Actual Normal (Rules)', 'Actual Anomaly (Rules)'])
    axes[1].set_title(f'Confusion Matrix: {best_name}')
    
    plt.tight_layout()
    save_figure(fig, 'unsupervised_analysis.png', 'model_comparison')
    plt.close(fig)
    
    # Add Unsupervised Predictions to DataFrame and save
    for name, preds in predictions.items():
        col_name = f"Unsupervised_{name.replace(' ', '')}_Anomaly"
        df_valid[col_name] = preds
    
    output_path = os.path.join(DATA_PROCESSED, "data_with_unsupervised.csv")
    df_valid.to_csv(output_path, index=False)
    print(f"\n  → Saved dataset with unsupervised labels: {output_path}")
    
    phase_complete(7, "Unsupervised Anomaly Detection")


if __name__ == "__main__":
    main()
