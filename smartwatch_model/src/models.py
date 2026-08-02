"""
Models module for the Smartwatch ML Research project.
Initializes and returns instances of various machine learning models.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


def get_traditional_models(random_state=42):
    """
    Get baseline traditional ML models.
    """
    return {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=random_state),
        'Decision Tree': DecisionTreeClassifier(random_state=random_state),
        'KNN': KNeighborsClassifier(),
        'Naive Bayes': GaussianNB(),
        'SVM': SVC(probability=True, random_state=random_state)
    }


def get_ensemble_models(random_state=42):
    """
    Get advanced ensemble and tree-based models.
    """
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1),
        'Extra Trees': ExtraTreesClassifier(n_estimators=100, random_state=random_state, n_jobs=-1),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=random_state, n_jobs=-1),
        'LightGBM': LGBMClassifier(random_state=random_state, n_jobs=-1, verbose=-1),
        'CatBoost': CatBoostClassifier(verbose=0, random_state=random_state, thread_count=-1)
    }
    
    # Voting Classifier
    estimators = [
        ('rf', models['Random Forest']),
        ('xgb', models['XGBoost']),
        ('lgb', models['LightGBM'])
    ]
    models['Voting Classifier (Soft)'] = VotingClassifier(estimators=estimators, voting='soft', n_jobs=-1)
    
    # Stacking Classifier (Meta learner = Logistic Regression)
    models['Stacking Classifier'] = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000, random_state=random_state),
        n_jobs=-1
    )
    
    return models


def get_all_supervised_models(random_state=42):
    """Get all supervised models."""
    models = get_traditional_models(random_state)
    models.update(get_ensemble_models(random_state))
    return models
