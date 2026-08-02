"""
Evaluation module for the Smartwatch ML Research project.
Provides metrics computation, statistical tests, and calibration analysis.
"""

import numpy as np
import pandas as pd
import time
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, brier_score_loss, log_loss
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import cross_val_score, StratifiedKFold
from tqdm import tqdm


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Compute full evaluation metrics for a trained model.
    
    Parameters
    ----------
    model : fitted sklearn-compatible model
    X_test : array-like
        Test features.
    y_test : array-like
        True labels.
    model_name : str
        Name for display.
    
    Returns
    -------
    dict
        Dictionary of metrics.
    """
    y_pred = model.predict(X_test)
    
    metrics = {
        'Model': model_name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1': f1_score(y_test, y_pred, zero_division=0),
    }
    
    # ROC-AUC (requires predict_proba)
    try:
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, 'decision_function'):
            y_proba = model.decision_function(X_test)
        else:
            y_proba = y_pred.astype(float)
        metrics['ROC_AUC'] = roc_auc_score(y_test, y_proba)
        metrics['PR_AUC'] = average_precision_score(y_test, y_proba)
    except Exception:
        metrics['ROC_AUC'] = 0.0
        metrics['PR_AUC'] = 0.0
    
    return metrics


def evaluate_model_timed(model, X_train, y_train, X_test, y_test, model_name="Model"):
    """
    Train + evaluate a model, tracking training time.
    
    Parameters
    ----------
    model : sklearn-compatible model (unfitted)
    X_train, y_train : Training data
    X_test, y_test : Test data
    model_name : str
    
    Returns
    -------
    dict : metrics including Train_Time
    fitted model
    """
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    
    metrics = evaluate_model(model, X_test, y_test, model_name)
    metrics['Train_Time'] = train_time
    
    return metrics, model


def cross_validate_model(model, X, y, cv=5, model_name="Model"):
    """
    Perform stratified cross-validation with progress bar.
    
    Parameters
    ----------
    model : sklearn-compatible model
    X : array-like
        Features.
    y : array-like
        Labels.
    cv : int
        Number of folds.
    model_name : str
    
    Returns
    -------
    dict
        Mean ± Std for each metric.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    
    fold_results = []
    pbar = tqdm(enumerate(skf.split(X, y)), total=cv,
                desc=f"  CV {model_name}", unit="fold",
                bar_format='{l_bar}{bar:20}{r_bar}')
    
    for fold_idx, (train_idx, val_idx) in pbar:
        from sklearn.base import clone
        fold_model = clone(model)
        
        X_tr, X_val = X.iloc[train_idx] if hasattr(X, 'iloc') else X[train_idx], \
                       X.iloc[val_idx] if hasattr(X, 'iloc') else X[val_idx]
        y_tr, y_val = y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx], \
                       y.iloc[val_idx] if hasattr(y, 'iloc') else y[val_idx]
        
        fold_model.fit(X_tr, y_tr)
        metrics = evaluate_model(fold_model, X_val, y_val, model_name)
        fold_results.append(metrics)
        pbar.set_postfix_str(f"F1={metrics['F1']:.3f}")
    
    # Aggregate
    result = {'Model': model_name}
    for metric in ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC']:
        values = [r[metric] for r in fold_results]
        result[f'{metric}_Mean'] = np.mean(values)
        result[f'{metric}_Std'] = np.std(values)
        result[f'{metric}_Summary'] = f"{np.mean(values):.4f} ± {np.std(values):.4f}"
    
    return result


def mcnemar_test(y_true, y_pred_a, y_pred_b):
    """
    McNemar's test comparing two classifiers.
    
    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred_a : array-like
        Predictions from model A.
    y_pred_b : array-like
        Predictions from model B.
    
    Returns
    -------
    dict
        Test statistic and p-value.
    """
    from scipy.stats import chi2
    
    # Build contingency table
    # b = A correct, B wrong
    # c = A wrong, B correct
    correct_a = (y_pred_a == y_true)
    correct_b = (y_pred_b == y_true)
    
    b = ((correct_a) & (~correct_b)).sum()  # A right, B wrong
    c = ((~correct_a) & (correct_b)).sum()  # A wrong, B right
    
    # McNemar's statistic (with continuity correction)
    if b + c == 0:
        return {'statistic': 0.0, 'p_value': 1.0, 'significant': False}
    
    statistic = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - chi2.cdf(statistic, df=1)
    
    return {
        'statistic': statistic,
        'p_value': p_value,
        'b_count': int(b),
        'c_count': int(c),
        'significant': p_value < 0.05
    }


def bootstrap_confidence_interval(y_true, y_pred, metric_fn, n_bootstrap=1000,
                                   confidence=0.95, random_state=42):
    """
    Compute bootstrap confidence interval for a metric.
    
    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
    metric_fn : callable
        Function(y_true, y_pred) -> float
    n_bootstrap : int
    confidence : float
    random_state : int
    
    Returns
    -------
    dict
        point_estimate, ci_lower, ci_upper
    """
    rng = np.random.RandomState(random_state)
    n = len(y_true)
    scores = []
    
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        try:
            score = metric_fn(np.array(y_true)[idx], np.array(y_pred)[idx])
            scores.append(score)
        except Exception:
            continue
    
    scores = np.array(scores)
    alpha = (1 - confidence) / 2
    
    return {
        'point_estimate': metric_fn(y_true, y_pred),
        'ci_lower': np.percentile(scores, alpha * 100),
        'ci_upper': np.percentile(scores, (1 - alpha) * 100),
        'n_bootstrap': n_bootstrap,
    }
