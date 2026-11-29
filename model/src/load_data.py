"""
load_data.py - Load the Pima Indians Diabetes dataset and print a quick summary.

Run from project root:
    python model/src/load_data.py
"""

import os
import pandas as pd


def load_diabetes_data():
    """Read model/data/diabetes.csv and add column names."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.normpath(os.path.join(script_dir, "..", "data", "diabetes.csv"))

    columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
        "Outcome",
    ]
    return pd.read_csv(csv_path, header=None, names=columns)


def print_summary(df):
    """Print basic shape, sample rows, types, nulls, and class counts."""
    print("ImmuCore - Dataset Summary (Pima Indians Diabetes)")
    print("-" * 50)
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n")

    print("First 5 rows:")
    print(df.head().to_string(index=False))

    print("\nBasic statistics:")
    print(df.describe().round(2).to_string())

    total_nulls = int(df.isnull().sum().sum())
    print(f"\nMissing (NaN) values: {total_nulls}")

    counts = df["Outcome"].value_counts()
    print("\nClass balance (Outcome):")
    for label, count in counts.items():
        name = "Diabetic" if label == 1 else "Not Diabetic"
        pct = (count / len(df)) * 100
        print(f"  {label} ({name}): {count} ({pct:.1f}%)")


if __name__ == "__main__":
    data = load_diabetes_data()
    print_summary(data)
