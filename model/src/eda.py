"""
eda.py - Exploratory Data Analysis for ImmuCore.

Checks hidden zero values, class balance, and saves summary charts
to model/notebooks/charts/.

Run from project root:
    python model/src/eda.py
"""

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")  # Save charts without opening a window
import matplotlib.pyplot as plt
import seaborn as sns

# Reuse load_diabetes_data() from the same folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_data import load_diabetes_data

warnings.filterwarnings("ignore", category=UserWarning)


def get_charts_dir():
    """Return path to model/notebooks/charts/ and create it if needed."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    charts_dir = os.path.normpath(os.path.join(script_dir, "..", "notebooks", "charts"))
    os.makedirs(charts_dir, exist_ok=True)
    return charts_dir


def check_hidden_zeros(df):
    """Count 0s in columns where 0 means 'not recorded'."""
    print("\nHidden missing values (zeros):")
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_cols:
        count = int((df[col] == 0).sum())
        pct = (count / len(df)) * 100
        print(f"  {col:15s}: {count:3d} zeros ({pct:.1f}%)")


def check_class_balance(df):
    """Print class counts and ratio for the target column."""
    print("\nClass balance:")
    counts = df["Outcome"].value_counts().sort_index()
    for label, count in counts.items():
        name = "Diabetic" if label == 1 else "Not Diabetic"
        pct = (count / len(df)) * 100
        print(f"  {label} ({name}): {count} ({pct:.1f}%)")

    ratio = counts[0] / counts[1]
    print(f"  Ratio (0 : 1): {ratio:.2f} : 1")


def save_histograms(df, charts_dir):
    """Save a grid of histograms split by diabetic vs non-diabetic."""
    features = [c for c in df.columns if c != "Outcome"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle("Feature Distributions by Outcome", fontsize=15, fontweight="bold")

    for i, feature in enumerate(features):
        ax = axes[i // 4][i % 4]
        ax.hist(df[df["Outcome"] == 0][feature], bins=25, alpha=0.6, color="#3498db", label="Not Diabetic (0)")
        ax.hist(df[df["Outcome"] == 1][feature], bins=25, alpha=0.6, color="#e74c3c", label="Diabetic (1)")
        ax.set_title(feature)
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)

    plt.tight_layout()
    path = os.path.join(charts_dir, "feature_distributions.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def save_correlation_heatmap(df, charts_dir):
    """Save a heatmap showing correlations between all columns."""
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, ax=ax)
    ax.set_title("Feature Correlation Matrix")

    plt.tight_layout()
    path = os.path.join(charts_dir, "correlation_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")

    print("\nCorrelations with Outcome:")
    target_corr = corr["Outcome"].drop("Outcome").sort_values(ascending=False)
    for feature, value in target_corr.items():
        print(f"  {feature:25s}: {value:+.3f}")


def save_box_plots(df, charts_dir):
    """Save box plots for each feature split by Outcome."""
    features = [c for c in df.columns if c != "Outcome"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle("Feature Box Plots by Outcome", fontsize=15, fontweight="bold")

    temp_df = df.copy()
    temp_df["Class"] = temp_df["Outcome"].map({0: "Not Diabetic", 1: "Diabetic"})

    for i, feature in enumerate(features):
        ax = axes[i // 4][i % 4]
        sns.boxplot(
            data=temp_df,
            x="Class",
            y=feature,
            hue="Class",
            palette=["#3498db", "#e74c3c"],
            legend=False,
            ax=ax,
        )
        ax.set_title(feature)
        ax.set_xlabel("")

    plt.tight_layout()
    path = os.path.join(charts_dir, "box_plots.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def main():
    df = load_diabetes_data()
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns.")

    charts_dir = get_charts_dir()
    check_hidden_zeros(df)
    check_class_balance(df)

    print("\nGenerating charts...")
    save_histograms(df, charts_dir)
    save_correlation_heatmap(df, charts_dir)
    save_box_plots(df, charts_dir)
    print("\nEDA complete.")


if __name__ == "__main__":
    main()
