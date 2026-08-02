"""
Explainability module for the Smartwatch ML Research project.
Provides wrappers for SHAP and LIME to interpret the tuned model.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
import lime
import lime.lime_tabular
import numpy as np


def run_shap_analysis(model, X, feature_names):
    """
    Run SHAP analysis on tree-based models and return summary plots.
    """
    # For XGBoost, use TreeExplainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    return explainer, shap_values


def plot_shap_summary(shap_values, X, feature_names):
    """Generate SHAP summary plot (beeswarm)."""
    fig = plt.figure(figsize=(10, 8))
    # shap plots directly on current axis
    shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
    plt.tight_layout()
    return fig


def plot_shap_bar(shap_values, X, feature_names):
    """Generate SHAP global importance bar plot."""
    fig = plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X, feature_names=feature_names, plot_type="bar", show=False)
    plt.tight_layout()
    return fig


def get_lime_explainer(X_train, feature_names):
    """Initialize LIME tabular explainer."""
    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        class_names=['Normal', 'Anomaly/High Risk'],
        discretize_continuous=True,
        random_state=42
    )
    return explainer
