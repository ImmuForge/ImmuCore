"""
train_model.py - Train, evaluate, and export the diabetes prediction model.

Uses stratified 5-fold cross-validation so median imputation and feature
scaling stay strictly inside each training fold (no data leakage).

Run from project root:
    python model/src/train_model.py
"""

import json
import os
import sys

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from load_data import load_diabetes_data


# Columns where 0 means "missing / not measured"
ZERO_IS_MISSING_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# Screening cutoff aligned with the API's moderate-risk threshold
SCREENING_THRESHOLD = 0.40


def build_model(model_type):
    """Create a fresh untrained scikit-learn classifier by name."""
    if model_type == "Logistic Regression":
        return LogisticRegression(max_iter=1000, random_state=42)
    if model_type == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=4, random_state=42
        )
    if model_type == "Gradient Boosting":
        return GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
        )
    raise ValueError(f"Unknown model type: {model_type}")


def find_non_zero_medians(df):
    """Compute the median of non-zero values for each lab column."""
    medians = {}
    for col in ZERO_IS_MISSING_COLS:
        non_zero = df[col][df[col] != 0]
        medians[col] = float(non_zero.median())
    return medians


def fill_zeros_with_medians(df, medians):
    """Replace 0s in lab columns using pre-computed medians."""
    cleaned = df.copy()
    for col in ZERO_IS_MISSING_COLS:
        cleaned[col] = cleaned[col].replace(0, medians[col])
    return cleaned


def run_5fold_cv(X, y, model_type, threshold):
    """Evaluate a model across 5 stratified folds and return average metrics."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    accs = []
    precs = []
    recs = []
    f1s = []
    aucs = []
    total_cm = np.zeros((2, 2), dtype=int)

    for train_idx, val_idx in skf.split(X, y):
        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]
        y_train = y[train_idx]
        y_val = y[val_idx]

        # Fit medians and scaler only on this fold's training rows
        fold_medians = find_non_zero_medians(X_train)
        X_train_clean = fill_zeros_with_medians(X_train, fold_medians)
        X_val_clean = fill_zeros_with_medians(X_val, fold_medians)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_clean.to_numpy())
        X_val_scaled = scaler.transform(X_val_clean.to_numpy())

        model = build_model(model_type)
        model.fit(X_train_scaled, y_train)

        y_prob = model.predict_proba(X_val_scaled)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)

        accs.append(accuracy_score(y_val, y_pred))
        precs.append(precision_score(y_val, y_pred))
        recs.append(recall_score(y_val, y_pred))
        f1s.append(f1_score(y_val, y_pred))
        aucs.append(roc_auc_score(y_val, y_prob))
        total_cm += confusion_matrix(y_val, y_pred)

    return {
        "accuracy": float(np.mean(accs)),
        "precision": float(np.mean(precs)),
        "recall": float(np.mean(recs)),
        "f1": float(np.mean(f1s)),
        "roc_auc": float(np.mean(aucs)),
        "confusion_matrix": total_cm,
    }


def main():
    print("ImmuCore - Model Training (Stratified 5-Fold CV)")
    print("=" * 55)

    df = load_diabetes_data()
    X = df[FEATURE_COLUMNS]
    y = df["Outcome"].to_numpy()
    print(f"Loaded {len(df)} samples ({int(y.sum())} positive).\n")

    experiments = [
        ("Logistic Regression", "Logistic Regression", 0.50),
        ("Logistic Regression (Screening 0.40)", "Logistic Regression", SCREENING_THRESHOLD),
        ("Random Forest", "Random Forest", 0.50),
        ("Random Forest (Screening 0.40)", "Random Forest", SCREENING_THRESHOLD),
        ("Gradient Boosting", "Gradient Boosting", 0.50),
        ("Gradient Boosting (Screening 0.40)", "Gradient Boosting", SCREENING_THRESHOLD),
    ]

    results = []
    for label, model_type, threshold in experiments:
        scores = run_5fold_cv(X, y, model_type, threshold)
        results.append({
            "name": label,
            "model_type": model_type,
            "threshold": threshold,
            "accuracy": scores["accuracy"],
            "precision": scores["precision"],
            "recall": scores["recall"],
            "f1": scores["f1"],
            "roc_auc": scores["roc_auc"],
            "confusion_matrix": scores["confusion_matrix"],
        })

        print(f"--- {label} ---")
        print(
            f"  Acc: {scores['accuracy']:.4f} | Prec: {scores['precision']:.4f} | "
            f"Rec: {scores['recall']:.4f} | F1: {scores['f1']:.4f} | "
            f"ROC-AUC: {scores['roc_auc']:.4f}"
        )

    # Pick the best model by highest ROC-AUC (and highest F1 on ties)
    best = results[0]
    for r in results[1:]:
        if r["roc_auc"] > best["roc_auc"]:
            best = r
        elif round(r["roc_auc"], 6) == round(best["roc_auc"], 6) and r["f1"] > best["f1"]:
            best = r

    print(f"\nBest model: {best['name']} (ROC-AUC={best['roc_auc']:.4f}, F1={best['f1']:.4f})")

    # Fit the winning model on the full dataset and save everything
    final_medians = find_non_zero_medians(X)
    X_clean = fill_zeros_with_medians(X, final_medians)

    final_scaler = StandardScaler()
    X_scaled = final_scaler.fit_transform(X_clean.to_numpy())

    final_model = build_model(best["model_type"])
    final_model.fit(X_scaled, y)

    exports_dir = os.path.normpath(os.path.join(script_dir, "..", "exports"))
    os.makedirs(exports_dir, exist_ok=True)

    joblib.dump(final_model, os.path.join(exports_dir, "diabetes_model.joblib"))
    joblib.dump(final_scaler, os.path.join(exports_dir, "scaler.joblib"))

    with open(os.path.join(exports_dir, "imputation_medians.json"), "w", encoding="utf-8") as f:
        json.dump(final_medians, f, indent=2)

    metrics_data = {
        "evaluation": "Stratified 5-Fold Cross-Validation",
        "best_model": best["name"],
        "decision_threshold": best["threshold"],
        "total_samples": int(len(X)),
        "feature_columns": FEATURE_COLUMNS,
        "models": [],
    }
    for r in results:
        metrics_data["models"].append({
            "name": r["name"],
            "threshold": r["threshold"],
            "accuracy": round(r["accuracy"], 4),
            "precision": round(r["precision"], 4),
            "recall": round(r["recall"], 4),
            "f1": round(r["f1"], 4),
            "roc_auc": round(r["roc_auc"], 4),
            "confusion_matrix": r["confusion_matrix"].tolist(),
        })

    with open(os.path.join(exports_dir, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)

    print(f"Saved model artifacts to {exports_dir}")


if __name__ == "__main__":
    main()
