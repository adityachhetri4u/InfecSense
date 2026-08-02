"""
Data preprocessing module for the Smartwatch ML Research project.
Handles cleaning, imputation, outlier handling, and scaling experiments.
"""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler, LabelEncoder
from scipy import stats


# ============================================================
# Step 1: Data Cleaning (deterministic, always applied)
# ============================================================

# Mapping of known typos to correct values
ACTIVITY_LEVEL_FIXES = {
    'Actve': 'Active',
    'Seddentary': 'Sedentary',
    'Highly_Active': 'Highly Active',
}

# Values that should be treated as NaN in numeric columns
ERROR_VALUES = ['ERROR', 'error', 'Error', 'N/A', 'n/a', 'NA', 'na', '--', '?']

# Values in Stress Level that are non-numeric
STRESS_TEXT_MAP = {
    'Very High': 10,
    'High': 8,
    'Medium': 5,
    'Low': 2,
    'Very Low': 1,
}


def clean_data(df):
    """
    Apply deterministic data cleaning to the raw dataset.
    
    Steps:
        1. Fix Activity Level typos
        2. Convert error strings in numeric columns to NaN
        3. Handle Stress Level mixed types (text → numeric)
        4. Convert numeric columns to proper dtypes
        5. Drop rows with missing User ID (can't attribute to a user)
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe.
    
    Returns
    -------
    pd.DataFrame
        Cleaned dataframe (may still have NaN values — imputation is separate).
    dict
        Cleaning report with counts of each fix applied.
    """
    df = df.copy()
    report = {}
    
    # --- 1. Fix Activity Level typos ---
    if 'Activity Level' in df.columns:
        original_values = df['Activity Level'].value_counts().to_dict()
        df['Activity Level'] = df['Activity Level'].replace(ACTIVITY_LEVEL_FIXES)
        fixed_count = sum(original_values.get(k, 0) for k in ACTIVITY_LEVEL_FIXES)
        report['activity_typos_fixed'] = fixed_count
        print(f"  [Clean] Fixed {fixed_count} Activity Level typos")
    
    # --- 2. Convert error strings to NaN in numeric columns ---
    numeric_cols = ['Heart Rate (BPM)', 'Blood Oxygen Level (%)', 
                    'Step Count', 'Sleep Duration (hours)']
    error_count = 0
    for col in numeric_cols:
        if col in df.columns:
            mask = df[col].astype(str).isin(ERROR_VALUES)
            n_errors = mask.sum()
            if n_errors > 0:
                df.loc[mask, col] = np.nan
                error_count += n_errors
    report['error_strings_replaced'] = error_count
    print(f"  [Clean] Replaced {error_count} error strings with NaN")
    
    # --- 3. Handle Stress Level mixed types ---
    if 'Stress Level' in df.columns:
        # Convert to object dtype to allow mixed assignments
        df['Stress Level'] = df['Stress Level'].astype(object)
        text_mask = df['Stress Level'].astype(str).str.strip().isin(STRESS_TEXT_MAP.keys())
        text_count = text_mask.sum()
        if text_count > 0:
            for idx in df.loc[text_mask].index:
                val = str(df.at[idx, 'Stress Level']).strip()
                df.at[idx, 'Stress Level'] = STRESS_TEXT_MAP.get(val, np.nan)
        report['stress_text_converted'] = text_count
        print(f"  [Clean] Converted {text_count} text Stress Level values to numeric")
    
    # --- 4. Convert to proper dtypes ---
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    if 'Stress Level' in df.columns:
        df['Stress Level'] = pd.to_numeric(df['Stress Level'], errors='coerce')
    
    if 'User ID' in df.columns:
        df['User ID'] = pd.to_numeric(df['User ID'], errors='coerce')
    
    # --- 5. Drop rows with missing User ID ---
    if 'User ID' in df.columns:
        missing_uid = df['User ID'].isnull().sum()
        df = df.dropna(subset=['User ID'])
        df['User ID'] = df['User ID'].astype(int)
        report['missing_userid_dropped'] = missing_uid
        print(f"  [Clean] Dropped {missing_uid} rows with missing User ID")
    
    report['final_shape'] = df.shape
    print(f"  [Clean] Final shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    return df, report


# ============================================================
# Step 2: Missing Value Imputation Strategies
# ============================================================

def impute_drop(df, numeric_cols):
    """Strategy A: Drop rows with any missing value in numeric columns."""
    df_out = df.dropna(subset=numeric_cols).copy()
    print(f"  [Impute:Drop] {len(df) - len(df_out)} rows dropped, {len(df_out)} remaining")
    return df_out


def impute_mean(df, numeric_cols):
    """Strategy B: Mean imputation."""
    df_out = df.copy()
    imputer = SimpleImputer(strategy='mean')
    df_out[numeric_cols] = imputer.fit_transform(df_out[numeric_cols])
    print(f"  [Impute:Mean] Imputed missing values with column means")
    return df_out, imputer


def impute_median(df, numeric_cols):
    """Strategy C: Median imputation."""
    df_out = df.copy()
    imputer = SimpleImputer(strategy='median')
    df_out[numeric_cols] = imputer.fit_transform(df_out[numeric_cols])
    print(f"  [Impute:Median] Imputed missing values with column medians")
    return df_out, imputer


def impute_knn(df, numeric_cols, n_neighbors=5):
    """Strategy D: KNN imputation."""
    df_out = df.copy()
    imputer = KNNImputer(n_neighbors=n_neighbors)
    df_out[numeric_cols] = imputer.fit_transform(df_out[numeric_cols])
    print(f"  [Impute:KNN] Imputed missing values using {n_neighbors}-NN")
    return df_out, imputer


# ============================================================
# Step 3: Outlier Handling Strategies
# ============================================================

def outliers_none(df, numeric_cols):
    """No outlier removal."""
    print(f"  [Outlier:None] Keeping all {len(df)} rows")
    return df.copy(), {}


def outliers_iqr(df, numeric_cols, factor=1.5):
    """IQR-based outlier removal."""
    df_out = df.copy()
    removed = {}
    for col in numeric_cols:
        Q1 = df_out[col].quantile(0.25)
        Q3 = df_out[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - factor * IQR
        upper = Q3 + factor * IQR
        mask = (df_out[col] >= lower) & (df_out[col] <= upper)
        n_removed = (~mask).sum()
        removed[col] = n_removed
        df_out = df_out[mask]
    total = sum(removed.values())
    print(f"  [Outlier:IQR] Removed {total} outlier rows (factor={factor})")
    return df_out, removed


def outliers_zscore(df, numeric_cols, threshold=3):
    """Z-score-based outlier removal."""
    df_out = df.copy()
    removed = {}
    for col in numeric_cols:
        z = np.abs(stats.zscore(df_out[col].dropna()))
        # Align z-scores with df_out index
        z_series = pd.Series(z, index=df_out[col].dropna().index)
        mask = z_series <= threshold
        n_removed = (~mask).sum()
        removed[col] = n_removed
        df_out = df_out.loc[df_out.index.isin(mask[mask].index) | df_out[col].isnull()]
    total = sum(removed.values())
    print(f"  [Outlier:Z-score] Removed {total} outlier rows (threshold={threshold})")
    return df_out, removed


def outliers_isolation_forest(df, numeric_cols, contamination=0.05):
    """Isolation Forest-based outlier detection."""
    from sklearn.ensemble import IsolationForest
    df_out = df.copy()
    # Only use rows without NaN for fitting
    clean_mask = df_out[numeric_cols].notna().all(axis=1)
    clf = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
    preds = clf.fit_predict(df_out.loc[clean_mask, numeric_cols])
    # -1 = outlier, 1 = inlier
    outlier_idx = df_out.loc[clean_mask].index[preds == -1]
    n_removed = len(outlier_idx)
    df_out = df_out.drop(outlier_idx)
    print(f"  [Outlier:IsoForest] Flagged {n_removed} outliers (contamination={contamination})")
    return df_out, {'IsolationForest': n_removed}


# ============================================================
# Step 4: Feature Scaling Strategies
# ============================================================

def get_scaler(method='standard'):
    """
    Get a scaler instance.
    
    Parameters
    ----------
    method : str
        One of: 'none', 'minmax', 'standard', 'robust'
    
    Returns
    -------
    scaler or None
    """
    scalers = {
        'none': None,
        'minmax': MinMaxScaler(),
        'standard': StandardScaler(),
        'robust': RobustScaler(),
    }
    return scalers.get(method, None)


def encode_activity_level(df):
    """
    Encode Activity Level as ordinal numeric values.
    
    Sedentary=0, Active=1, Highly Active=2
    """
    df_out = df.copy()
    activity_map = {
        'Sedentary': 0,
        'Active': 1,
        'Highly Active': 2,
    }
    if 'Activity Level' in df_out.columns:
        df_out['Activity_Level_Encoded'] = df_out['Activity Level'].map(activity_map)
        unmapped = df_out['Activity_Level_Encoded'].isnull().sum()
        if unmapped > 0:
            print(f"  [Encode] Warning: {unmapped} Activity Level values could not be mapped")
    return df_out
