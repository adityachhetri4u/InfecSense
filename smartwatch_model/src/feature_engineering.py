"""
Feature engineering module for the Smartwatch ML Research project.
Creates derived physiological features from cleaned smartwatch data.
"""

import pandas as pd
import numpy as np


def engineer_features(df):
    """
    Create engineered features from cleaned smartwatch data.
    
    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe with columns:
        Heart Rate (BPM), Blood Oxygen Level (%), Step Count,
        Sleep Duration (hours), Activity Level, Stress Level
    
    Returns
    -------
    pd.DataFrame
        Dataframe with original + engineered features.
    list
        Names of newly created features.
    """
    df = df.copy()
    new_features = []
    
    # ---- Heart Rate Features ----
    if 'Heart Rate (BPM)' in df.columns:
        median_hr = df['Heart Rate (BPM)'].median()
        
        # Heart Rate Elevation: deviation from population median
        df['HR_Elevation'] = df['Heart Rate (BPM)'] - median_hr
        new_features.append('HR_Elevation')
        
        # High HR Flag: above 90th percentile
        hr_90 = df['Heart Rate (BPM)'].quantile(0.90)
        df['High_HR_Flag'] = (df['Heart Rate (BPM)'] > hr_90).astype(int)
        new_features.append('High_HR_Flag')
        
        # HR Z-score: standardized deviation
        hr_std = df['Heart Rate (BPM)'].std()
        if hr_std > 0:
            df['HR_Zscore'] = (df['Heart Rate (BPM)'] - median_hr) / hr_std
            new_features.append('HR_Zscore')
    
    # ---- Blood Oxygen Features ----
    if 'Blood Oxygen Level (%)' in df.columns:
        # SpO2 Deficit: how far below 100%
        df['SpO2_Deficit'] = 100.0 - df['Blood Oxygen Level (%)']
        new_features.append('SpO2_Deficit')
        
        # Low SpO2 Flag: below clinical threshold of 95%
        df['Low_SpO2_Flag'] = (df['Blood Oxygen Level (%)'] < 95.0).astype(int)
        new_features.append('Low_SpO2_Flag')
    
    # ---- Sleep Features ----
    if 'Sleep Duration (hours)' in df.columns:
        # Sleep Deficit: deviation from recommended 7.5 hours
        df['Sleep_Deficit'] = 7.5 - df['Sleep Duration (hours)']
        new_features.append('Sleep_Deficit')
        
        # Low Sleep Flag: below 6 hours
        df['Low_Sleep_Flag'] = (df['Sleep Duration (hours)'] < 6.0).astype(int)
        new_features.append('Low_Sleep_Flag')
        
        # Sleep Z-score
        sleep_median = df['Sleep Duration (hours)'].median()
        sleep_std = df['Sleep Duration (hours)'].std()
        if sleep_std > 0:
            df['Sleep_Zscore'] = (df['Sleep Duration (hours)'] - sleep_median) / sleep_std
            new_features.append('Sleep_Zscore')
    
    # ---- Activity Features ----
    if 'Step Count' in df.columns:
        median_steps = df['Step Count'].median()
        
        # Activity Ratio: relative to population median
        if median_steps > 0:
            df['Activity_Ratio'] = df['Step Count'] / median_steps
            new_features.append('Activity_Ratio')
        
        # Low Activity Flag: below 25th percentile
        steps_25 = df['Step Count'].quantile(0.25)
        df['Low_Activity_Flag'] = (df['Step Count'] < steps_25).astype(int)
        new_features.append('Low_Activity_Flag')
    
    # ---- Stress Features ----
    if 'Stress Level' in df.columns:
        # Stress Index: normalized 0-1
        stress_max = df['Stress Level'].max()
        if stress_max > 0:
            df['Stress_Index'] = df['Stress Level'] / stress_max
            new_features.append('Stress_Index')
        
        # High Stress Flag: above 7
        df['High_Stress_Flag'] = (df['Stress Level'] > 7).astype(int)
        new_features.append('High_Stress_Flag')
    
    # ---- Interaction Features ----
    if 'Heart Rate (BPM)' in df.columns and 'Stress Level' in df.columns:
        # HR × Stress Interaction
        df['HR_Stress_Interaction'] = df['Heart Rate (BPM)'] * df['Stress Level']
        new_features.append('HR_Stress_Interaction')
    
    if 'Step Count' in df.columns and 'Sleep Duration (hours)' in df.columns:
        # Activity-Sleep Ratio
        df['Activity_Sleep_Ratio'] = df['Step Count'] / df['Sleep Duration (hours)'].clip(lower=0.5)
        new_features.append('Activity_Sleep_Ratio')
    
    # ---- Combined Deviation Score ----
    # Sum of z-scores across key features (higher = more abnormal)
    zscore_cols = [c for c in ['HR_Zscore', 'Sleep_Zscore'] if c in df.columns]
    flag_cols = [c for c in ['High_HR_Flag', 'Low_SpO2_Flag', 'Low_Sleep_Flag', 
                              'Low_Activity_Flag', 'High_Stress_Flag'] if c in df.columns]
    
    if flag_cols:
        df['Combined_Flag_Score'] = df[flag_cols].sum(axis=1)
        new_features.append('Combined_Flag_Score')
    
    if zscore_cols:
        # For z-scores, we want high HR (positive) and low sleep (negative → flip sign)
        deviation = pd.DataFrame(index=df.index)
        if 'HR_Zscore' in df.columns:
            deviation['hr'] = df['HR_Zscore'].clip(-3, 3)
        if 'Sleep_Zscore' in df.columns:
            deviation['sleep'] = -df['Sleep_Zscore'].clip(-3, 3)  # negative = bad
        df['Combined_Zscore_Deviation'] = deviation.mean(axis=1)
        new_features.append('Combined_Zscore_Deviation')
    
    print(f"  [Feature Engineering] Created {len(new_features)} new features:")
    for f in new_features:
        print(f"    • {f}")
    
    return df, new_features


def get_feature_columns(df, include_engineered=True):
    """
    Get the list of numeric feature columns suitable for ML.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with all features.
    include_engineered : bool
        Whether to include engineered features.
    
    Returns
    -------
    list
        Column names for ML features.
    """
    # Base numeric features (after encoding)
    base_numeric = ['Heart Rate (BPM)', 'Blood Oxygen Level (%)', 'Step Count',
                     'Sleep Duration (hours)', 'Stress Level']
    
    if 'Activity_Level_Encoded' in df.columns:
        base_numeric.append('Activity_Level_Encoded')
    
    if not include_engineered:
        return [c for c in base_numeric if c in df.columns]
    
    # All numeric columns except User ID
    all_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude = ['User ID']
    return [c for c in all_numeric if c not in exclude]
