"""
Rule-based baseline engine for the Smartwatch ML Research project.

This module implements a deterministic, clinically-grounded rule engine
that serves as the baseline all ML models must beat.

It also produces the proxy risk labels used in supervised experiments.
"""

import pandas as pd
import numpy as np


class RuleBasedRiskEngine:
    """
    Rule-based physiological risk scorer.
    
    Uses population-level percentile thresholds to flag abnormal readings.
    A composite risk score is computed as the fraction of flags triggered.
    
    This serves two purposes:
    1. Baseline predictor (Experiment 1) — ML must beat this.
    2. Label generator — Produces supervised target labels for Experiments 2/3.
    """
    
    def __init__(self, hr_high_pct=75, spo2_low_pct=25, sleep_low_pct=25,
                 steps_low_pct=25, stress_high_threshold=7):
        """
        Parameters
        ----------
        hr_high_pct : int
            Percentile above which heart rate is considered elevated.
        spo2_low_pct : int
            Percentile below which SpO2 is considered low.
        sleep_low_pct : int
            Percentile below which sleep is considered inadequate.
        steps_low_pct : int
            Percentile below which step count is considered low.
        stress_high_threshold : float
            Absolute threshold above which stress is considered high.
        """
        self.hr_high_pct = hr_high_pct
        self.spo2_low_pct = spo2_low_pct
        self.sleep_low_pct = sleep_low_pct
        self.steps_low_pct = steps_low_pct
        self.stress_high_threshold = stress_high_threshold
        
        # Fitted thresholds (set during fit)
        self.thresholds_ = {}
    
    def fit(self, df):
        """
        Compute thresholds from the training data.
        
        Parameters
        ----------
        df : pd.DataFrame
            Cleaned dataframe.
        
        Returns
        -------
        self
        """
        self.thresholds_ = {}
        
        if 'Heart Rate (BPM)' in df.columns:
            self.thresholds_['hr_high'] = df['Heart Rate (BPM)'].quantile(
                self.hr_high_pct / 100)
        
        if 'Blood Oxygen Level (%)' in df.columns:
            self.thresholds_['spo2_low'] = df['Blood Oxygen Level (%)'].quantile(
                self.spo2_low_pct / 100)
        
        if 'Sleep Duration (hours)' in df.columns:
            self.thresholds_['sleep_low'] = df['Sleep Duration (hours)'].quantile(
                self.sleep_low_pct / 100)
        
        if 'Step Count' in df.columns:
            self.thresholds_['steps_low'] = df['Step Count'].quantile(
                self.steps_low_pct / 100)
        
        self.thresholds_['stress_high'] = self.stress_high_threshold
        
        print("  [RuleEngine] Fitted thresholds:")
        for k, v in self.thresholds_.items():
            print(f"    • {k}: {v:.2f}")
        
        return self
    
    def score(self, df):
        """
        Compute risk scores for each row.
        
        Parameters
        ----------
        df : pd.DataFrame
            Dataframe to score.
        
        Returns
        -------
        pd.DataFrame
            Original df with added columns:
            - Rule_HR_Flag, Rule_SpO2_Flag, Rule_Sleep_Flag, 
              Rule_Steps_Flag, Rule_Stress_Flag
            - Rule_Risk_Score (0.0 to 1.0)
            - Rule_Risk_Label ('Low Risk', 'Moderate Risk', 'High Risk')
            - Rule_Binary_Label (0 or 1, threshold at >= 0.6)
        """
        df = df.copy()
        flags = []
        
        # --- Individual flags ---
        if 'hr_high' in self.thresholds_ and 'Heart Rate (BPM)' in df.columns:
            df['Rule_HR_Flag'] = (df['Heart Rate (BPM)'] > self.thresholds_['hr_high']).astype(int)
            flags.append('Rule_HR_Flag')
        
        if 'spo2_low' in self.thresholds_ and 'Blood Oxygen Level (%)' in df.columns:
            df['Rule_SpO2_Flag'] = (df['Blood Oxygen Level (%)'] < self.thresholds_['spo2_low']).astype(int)
            flags.append('Rule_SpO2_Flag')
        
        if 'sleep_low' in self.thresholds_ and 'Sleep Duration (hours)' in df.columns:
            df['Rule_Sleep_Flag'] = (df['Sleep Duration (hours)'] < self.thresholds_['sleep_low']).astype(int)
            flags.append('Rule_Sleep_Flag')
        
        if 'steps_low' in self.thresholds_ and 'Step Count' in df.columns:
            df['Rule_Steps_Flag'] = (df['Step Count'] < self.thresholds_['steps_low']).astype(int)
            flags.append('Rule_Steps_Flag')
        
        if 'stress_high' in self.thresholds_ and 'Stress Level' in df.columns:
            df['Rule_Stress_Flag'] = (df['Stress Level'] > self.thresholds_['stress_high']).astype(int)
            flags.append('Rule_Stress_Flag')
        
        # --- Composite risk score ---
        if flags:
            df['Rule_Risk_Score'] = df[flags].sum(axis=1) / len(flags)
        else:
            df['Rule_Risk_Score'] = 0.0
        
        # --- Categorical label ---
        df['Rule_Risk_Label'] = pd.cut(
            df['Rule_Risk_Score'],
            bins=[-0.01, 0.2, 0.4, 1.01],
            labels=['Low Risk', 'Moderate Risk', 'High Risk']
        )
        
        # --- Binary label for supervised ML ---
        df['Rule_Binary_Label'] = (df['Rule_Risk_Score'] >= 0.6).astype(int)
        
        # --- Report ---
        print("\n  [RuleEngine] Risk Distribution:")
        print(f"    {'Label':<18} {'Count':>8} {'Pct':>8}")
        print(f"    {'─' * 36}")
        for label in ['Low Risk', 'Moderate Risk', 'High Risk']:
            count = (df['Rule_Risk_Label'] == label).sum()
            pct = count / len(df) * 100
            print(f"    {label:<18} {count:>8} {pct:>7.1f}%")
        
        print(f"\n  [RuleEngine] Binary Label (>=0.6 threshold):")
        print(f"    Negative (0): {(df['Rule_Binary_Label'] == 0).sum():>6} "
              f"({(df['Rule_Binary_Label'] == 0).mean() * 100:.1f}%)")
        print(f"    Positive (1): {(df['Rule_Binary_Label'] == 1).sum():>6} "
              f"({(df['Rule_Binary_Label'] == 1).mean() * 100:.1f}%)")
        
        return df
    
    def predict(self, df):
        """
        Return binary predictions (for sklearn-compatible evaluation).
        
        Parameters
        ----------
        df : pd.DataFrame
            Dataframe to predict on.
        
        Returns
        -------
        np.ndarray
            Binary predictions (0 or 1).
        """
        scored = self.score(df)
        return scored['Rule_Binary_Label'].values
    
    def predict_proba(self, df):
        """
        Return risk probabilities (for sklearn-compatible evaluation).
        
        Parameters
        ----------
        df : pd.DataFrame
            Dataframe to predict on.
        
        Returns
        -------
        np.ndarray
            Risk scores (0.0 to 1.0).
        """
        scored = self.score(df)
        return scored['Rule_Risk_Score'].values
    
    def get_rules_description(self):
        """Return a human-readable description of the rules."""
        lines = ["Rule-Based Risk Engine:"]
        lines.append(f"  IF Heart Rate > {self.thresholds_.get('hr_high', '?'):.1f} BPM → Flag")
        lines.append(f"  IF Blood Oxygen < {self.thresholds_.get('spo2_low', '?'):.1f}% → Flag")
        lines.append(f"  IF Sleep Duration < {self.thresholds_.get('sleep_low', '?'):.1f} hrs → Flag")
        lines.append(f"  IF Step Count < {self.thresholds_.get('steps_low', '?'):.0f} → Flag")
        lines.append(f"  IF Stress Level > {self.thresholds_.get('stress_high', '?'):.0f} → Flag")
        lines.append(f"  Risk Score = Fraction of flags triggered")
        lines.append(f"  High Risk = Score >= 0.6 (3+ flags out of 5)")
        return "\n".join(lines)
