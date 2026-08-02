"""
Phase 1: Exploratory Data Analysis (EDA)
=========================================
Comprehensive analysis of the raw smartwatch health dataset.
Generates histograms, boxplots, correlation heatmap, missing value analysis,
and distribution plots — saved to results/figures/eda/.

Run: python -m scripts.02_eda
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import phase_header, phase_complete, save_figure, RESULTS_FIGURES
from src.data_loader import load_raw_data, dataset_summary

warnings.filterwarnings('ignore')

# Plot style
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#2196F3', '#FF5722', '#4CAF50', '#FFC107', '#9C27B0', '#00BCD4']


def plot_missing_values(df):
    """Generate missing value analysis plots."""
    print("  [EDA] Plotting missing value analysis...")
    
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({'Count': missing, 'Percentage': missing_pct})
    missing_df = missing_df[missing_df['Count'] > 0].sort_values('Count', ascending=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Missing Value Analysis', fontsize=16, fontweight='bold', y=1.02)
    
    # Bar chart
    if len(missing_df) > 0:
        bars = axes[0].barh(missing_df.index, missing_df['Count'], color=COLORS[1], alpha=0.8)
        axes[0].set_xlabel('Missing Count')
        axes[0].set_title('Missing Values by Column')
        for bar, pct in zip(bars, missing_df['Percentage']):
            axes[0].text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
                        f'{pct:.1f}%', va='center', fontsize=10)
    else:
        axes[0].text(0.5, 0.5, 'No missing values', ha='center', va='center',
                    transform=axes[0].transAxes, fontsize=14)
        axes[0].set_title('Missing Values by Column')
    
    # Heatmap of missing pattern
    missing_matrix = df.isnull().astype(int)
    # Sample rows for visualization
    sample_size = min(200, len(df))
    sample_idx = np.random.RandomState(42).choice(len(df), sample_size, replace=False)
    sample_idx.sort()
    
    sns.heatmap(missing_matrix.iloc[sample_idx], cbar=True, yticklabels=False,
                cmap='YlOrRd', ax=axes[1])
    axes[1].set_title(f'Missing Pattern (sample of {sample_size} rows)')
    axes[1].set_xlabel('Columns')
    
    plt.tight_layout()
    save_figure(fig, 'missing_values.png', 'eda')
    plt.close(fig)


def plot_distributions(df):
    """Generate distribution histograms for all numeric columns."""
    print("  [EDA] Plotting feature distributions...")
    
    # Identify columns that should be numeric
    numeric_attempt_cols = ['Heart Rate (BPM)', 'Blood Oxygen Level (%)',
                            'Step Count', 'Sleep Duration (hours)', 'Stress Level']
    
    # Convert to numeric (coerce errors to NaN for plotting)
    plot_df = df.copy()
    for col in numeric_attempt_cols:
        if col in plot_df.columns:
            plot_df[col] = pd.to_numeric(plot_df[col], errors='coerce')
    
    numeric_cols = [c for c in numeric_attempt_cols if c in plot_df.columns]
    n_cols = len(numeric_cols)
    
    if n_cols == 0:
        print("  [EDA] No numeric columns found for distribution plots.")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Feature Distributions', fontsize=16, fontweight='bold', y=1.02)
    axes = axes.flatten()
    
    for i, col in enumerate(tqdm(numeric_cols, desc="  Distributions", unit="col")):
        data = plot_df[col].dropna()
        
        axes[i].hist(data, bins=50, color=COLORS[i % len(COLORS)], alpha=0.7, edgecolor='white')
        axes[i].axvline(data.mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean: {data.mean():.1f}')
        axes[i].axvline(data.median(), color='green', linestyle='--', linewidth=1.5, label=f'Median: {data.median():.1f}')
        axes[i].set_title(col, fontsize=12, fontweight='bold')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Frequency')
        axes[i].legend(fontsize=8)
        
        # Add stats text
        stats_text = f'n={len(data):,}\nStd={data.std():.1f}\nSkew={data.skew():.2f}'
        axes[i].text(0.98, 0.98, stats_text, transform=axes[i].transAxes,
                    va='top', ha='right', fontsize=8,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Hide unused subplot(s)
    for j in range(n_cols, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    save_figure(fig, 'distributions.png', 'eda')
    plt.close(fig)


def plot_boxplots(df):
    """Generate boxplots for outlier detection."""
    print("  [EDA] Plotting boxplots for outlier detection...")
    
    numeric_attempt_cols = ['Heart Rate (BPM)', 'Blood Oxygen Level (%)',
                            'Step Count', 'Sleep Duration (hours)', 'Stress Level']
    
    plot_df = df.copy()
    for col in numeric_attempt_cols:
        if col in plot_df.columns:
            plot_df[col] = pd.to_numeric(plot_df[col], errors='coerce')
    
    numeric_cols = [c for c in numeric_attempt_cols if c in plot_df.columns]
    n_cols = len(numeric_cols)
    
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 6))
    fig.suptitle('Boxplots — Outlier Detection', fontsize=16, fontweight='bold', y=1.02)
    
    if n_cols == 1:
        axes = [axes]
    
    for i, col in enumerate(numeric_cols):
        data = plot_df[col].dropna()
        bp = axes[i].boxplot(data, patch_artist=True, widths=0.6,
                             boxprops=dict(facecolor=COLORS[i % len(COLORS)], alpha=0.6),
                             medianprops=dict(color='red', linewidth=2),
                             flierprops=dict(marker='o', markerfacecolor='red', markersize=4, alpha=0.5))
        axes[i].set_title(col, fontsize=10, fontweight='bold')
        axes[i].set_ylabel(col)
        
        # Count outliers (IQR method)
        Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
        IQR = Q3 - Q1
        outliers = ((data < Q1 - 1.5 * IQR) | (data > Q3 + 1.5 * IQR)).sum()
        axes[i].text(0.5, -0.12, f'Outliers: {outliers}', transform=axes[i].transAxes,
                    ha='center', fontsize=9, color='red')
    
    plt.tight_layout()
    save_figure(fig, 'boxplots.png', 'eda')
    plt.close(fig)


def plot_correlation(df):
    """Generate correlation heatmap."""
    print("  [EDA] Plotting correlation matrix...")
    
    numeric_attempt_cols = ['Heart Rate (BPM)', 'Blood Oxygen Level (%)',
                            'Step Count', 'Sleep Duration (hours)', 'Stress Level']
    
    plot_df = df.copy()
    for col in numeric_attempt_cols:
        if col in plot_df.columns:
            plot_df[col] = pd.to_numeric(plot_df[col], errors='coerce')
    
    numeric_cols = [c for c in numeric_attempt_cols if c in plot_df.columns]
    corr = plot_df[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    sns.heatmap(corr, mask=mask, annot=True, fmt='.3f', cmap='RdBu_r',
                center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
                cbar_kws={'label': 'Pearson Correlation'}, ax=ax)
    
    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    save_figure(fig, 'correlation.png', 'eda')
    plt.close(fig)


def plot_activity_levels(df):
    """Analyze Activity Level categorical column including typos."""
    print("  [EDA] Plotting Activity Level analysis...")
    
    if 'Activity Level' not in df.columns:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Activity Level Analysis', fontsize=16, fontweight='bold', y=1.02)
    
    # Raw values (with typos)
    value_counts = df['Activity Level'].value_counts()
    colors_map = []
    correct_values = {'Sedentary', 'Active', 'Highly Active'}
    for val in value_counts.index:
        if val in correct_values:
            colors_map.append('#4CAF50')
        else:
            colors_map.append('#FF5722')  # Red for typos
    
    bars = axes[0].barh(value_counts.index, value_counts.values, color=colors_map, alpha=0.8)
    axes[0].set_xlabel('Count')
    axes[0].set_title('Raw Values (Red = Typos)')
    for bar, val in zip(bars, value_counts.values):
        axes[0].text(bar.get_width() + 20, bar.get_y() + bar.get_height()/2,
                    f'{val:,}', va='center', fontsize=10)
    
    # Percentage breakdown
    axes[1].pie(value_counts.values, labels=value_counts.index, autopct='%1.1f%%',
                colors=[COLORS[i % len(COLORS)] for i in range(len(value_counts))],
                startangle=90)
    axes[1].set_title('Distribution')
    
    plt.tight_layout()
    save_figure(fig, 'activity_levels.png', 'eda')
    plt.close(fig)


def plot_stress_levels(df):
    """Analyze Stress Level mixed types."""
    print("  [EDA] Plotting Stress Level analysis...")
    
    if 'Stress Level' not in df.columns:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Stress Level Analysis', fontsize=16, fontweight='bold', y=1.02)
    
    # Identify non-numeric values
    stress_series = df['Stress Level'].copy()
    numeric_mask = pd.to_numeric(stress_series, errors='coerce').notna()
    non_numeric = stress_series[~numeric_mask & stress_series.notna()]
    
    # Type breakdown
    type_counts = {
        'Numeric': numeric_mask.sum(),
        'Non-Numeric': (~numeric_mask & stress_series.notna()).sum(),
        'Missing': stress_series.isna().sum(),
    }
    axes[0].bar(type_counts.keys(), type_counts.values(),
               color=[COLORS[0], COLORS[1], COLORS[3]], alpha=0.8)
    axes[0].set_title('Value Types')
    axes[0].set_ylabel('Count')
    for i, (k, v) in enumerate(type_counts.items()):
        axes[0].text(i, v + 20, f'{v:,}', ha='center', fontsize=11)
    
    if len(non_numeric) > 0:
        print(f"    Non-numeric Stress Level values: {non_numeric.value_counts().to_dict()}")
    
    # Numeric distribution
    numeric_stress = pd.to_numeric(stress_series, errors='coerce').dropna()
    axes[1].hist(numeric_stress, bins=range(0, 12), color=COLORS[4], alpha=0.7,
                edgecolor='white', align='left')
    axes[1].set_title('Distribution (Numeric Values Only)')
    axes[1].set_xlabel('Stress Level')
    axes[1].set_ylabel('Frequency')
    axes[1].set_xticks(range(0, 11))
    
    plt.tight_layout()
    save_figure(fig, 'stress_levels.png', 'eda')
    plt.close(fig)


def plot_scatter_matrix(df):
    """Generate selected scatter plots between key features."""
    print("  [EDA] Plotting scatter matrix...")
    
    numeric_attempt_cols = ['Heart Rate (BPM)', 'Blood Oxygen Level (%)',
                            'Step Count', 'Sleep Duration (hours)']
    
    plot_df = df.copy()
    for col in numeric_attempt_cols:
        if col in plot_df.columns:
            plot_df[col] = pd.to_numeric(plot_df[col], errors='coerce')
    
    numeric_cols = [c for c in numeric_attempt_cols if c in plot_df.columns]
    
    # Sample for faster plotting
    sample = plot_df[numeric_cols].dropna().sample(n=min(2000, len(plot_df)), random_state=42)
    
    n = len(numeric_cols)
    fig, axes = plt.subplots(n, n, figsize=(16, 16))
    fig.suptitle('Feature Scatter Matrix', fontsize=16, fontweight='bold', y=1.01)
    
    for i in range(n):
        for j in range(n):
            if i == j:
                axes[i][j].hist(sample[numeric_cols[i]], bins=30,
                               color=COLORS[i % len(COLORS)], alpha=0.7, edgecolor='white')
            else:
                axes[i][j].scatter(sample[numeric_cols[j]], sample[numeric_cols[i]],
                                  alpha=0.3, s=5, color=COLORS[0])
            
            if j == 0:
                axes[i][j].set_ylabel(numeric_cols[i], fontsize=8)
            if i == n - 1:
                axes[i][j].set_xlabel(numeric_cols[j], fontsize=8)
    
    plt.tight_layout()
    save_figure(fig, 'scatter_matrix.png', 'eda')
    plt.close(fig)


def print_data_quality_report(df):
    """Print a comprehensive data quality report."""
    print("\n" + "=" * 70)
    print("  DATA QUALITY REPORT")
    print("=" * 70)
    
    # Unique User IDs
    if 'User ID' in df.columns:
        user_ids = pd.to_numeric(df['User ID'], errors='coerce')
        valid_ids = user_ids.dropna()
        print(f"\n  User IDs:")
        print(f"    Valid:       {len(valid_ids):>8,}")
        print(f"    Missing:     {user_ids.isna().sum():>8,}")
        print(f"    Unique:      {valid_ids.nunique():>8,}")
    
    # Duplicates
    dupes = df.duplicated().sum()
    print(f"\n  Duplicates:    {dupes:>8,}")
    
    # Data type issues
    print(f"\n  Data Type Issues:")
    for col in df.columns:
        n_total = len(df)
        n_missing = df[col].isna().sum()
        if col in ['Heart Rate (BPM)', 'Blood Oxygen Level (%)', 'Step Count',
                    'Sleep Duration (hours)', 'Stress Level', 'User ID']:
            numeric_vals = pd.to_numeric(df[col], errors='coerce')
            n_non_numeric = n_total - n_missing - numeric_vals.notna().sum()
            if n_non_numeric > 0:
                print(f"    {col}: {n_non_numeric} non-numeric values found")
    
    # Value ranges for numeric columns
    print(f"\n  Value Ranges (numeric only):")
    print(f"  {'Column':<30} {'Min':>10} {'Max':>10} {'Mean':>10} {'Median':>10}")
    print(f"  {'─' * 72}")
    for col in ['Heart Rate (BPM)', 'Blood Oxygen Level (%)', 'Step Count',
                'Sleep Duration (hours)', 'Stress Level']:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors='coerce').dropna()
            if len(vals) > 0:
                print(f"  {col:<30} {vals.min():>10.1f} {vals.max():>10.1f} "
                      f"{vals.mean():>10.1f} {vals.median():>10.1f}")
    
    # Suspicious values
    print(f"\n  Suspicious Values:")
    if 'Heart Rate (BPM)' in df.columns:
        hr = pd.to_numeric(df['Heart Rate (BPM)'], errors='coerce')
        extreme_hr = ((hr < 30) | (hr > 200)).sum()
        print(f"    Heart Rate < 30 or > 200 BPM: {extreme_hr}")
    
    if 'Blood Oxygen Level (%)' in df.columns:
        spo2 = pd.to_numeric(df['Blood Oxygen Level (%)'], errors='coerce')
        extreme_spo2 = ((spo2 < 85) | (spo2 > 100)).sum()
        print(f"    SpO2 < 85% or > 100%: {extreme_spo2}")
    
    if 'Sleep Duration (hours)' in df.columns:
        sleep = pd.to_numeric(df['Sleep Duration (hours)'], errors='coerce')
        extreme_sleep = ((sleep < 0) | (sleep > 24)).sum()
        print(f"    Sleep < 0 or > 24 hours: {extreme_sleep}")
    
    if 'Step Count' in df.columns:
        steps = pd.to_numeric(df['Step Count'], errors='coerce')
        extreme_steps = ((steps < 0) | (steps > 50000)).sum()
        print(f"    Steps < 0 or > 50,000: {extreme_steps}")
    
    print("=" * 70)


def main():
    phase_header(1, "Exploratory Data Analysis")
    
    # Load raw data
    print("  Loading raw dataset...\n")
    df = load_raw_data()
    
    # Dataset summary
    summary = dataset_summary(df)
    
    # Data quality report
    print_data_quality_report(df)
    
    # Generate all plots
    print("\n  Generating visualizations...\n")
    
    steps = [
        ("Missing Values", plot_missing_values),
        ("Distributions", plot_distributions),
        ("Boxplots", plot_boxplots),
        ("Correlation", plot_correlation),
        ("Activity Levels", plot_activity_levels),
        ("Stress Levels", plot_stress_levels),
        ("Scatter Matrix", plot_scatter_matrix),
    ]
    
    for name, func in tqdm(steps, desc="  EDA Plots", unit="plot",
                           bar_format='{l_bar}{bar:30}{r_bar}'):
        try:
            func(df)
        except Exception as e:
            print(f"  ⚠ Error in {name}: {e}")
    
    phase_complete(1, "Exploratory Data Analysis")
    print(f"  All plots saved to: {os.path.join(RESULTS_FIGURES, 'eda')}")


if __name__ == "__main__":
    main()
