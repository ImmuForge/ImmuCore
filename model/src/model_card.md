# ImmuCore — Model Card

## Model Details

- **Project:** ImmuCore (ML-Powered Diabetes Risk Screening)
- **Model Type:** `RandomForestClassifier` (`scikit-learn`, `n_estimators=200`, `max_depth=6`, `min_samples_leaf=4`, `random_state=42`)
- **Decision Threshold:** `0.40` (aligned with the API's moderate-risk screening cutoff to capture more true-positive cases)
- **Task:** Binary classification (`Outcome`: `0` = non-diabetic, `1` = diabetic)
- **Artifacts:**
  - `model/exports/diabetes_model.joblib`
  - `model/exports/scaler.joblib`
  - `model/exports/imputation_medians.json`
  - `model/exports/model_metrics.json`

---

## Intended Use

- **Intended Use:** Educational demo and statistical risk screening tool. Users enter 8 health-check numbers and receive an estimated risk tier (`low`, `moderate`, `high`) plus plain-language lifestyle precautions.
- **Out-of-Scope / Not Intended For:** Clinical diagnosis, prescribing medication, replacing lab tests, or making medical treatment decisions.

> **Medical Disclaimer:** This model estimates statistical risk from historical population data. It is **not** a medical device and **not** a diagnosis. Always consult a qualified healthcare professional.

---

## Training Data & Preprocessing

- **Dataset:** Pima Indians Diabetes Database (`model/data/diabetes.csv`, sourced from Kaggle / UCI)
- **Size:** 768 rows, 8 numeric features, 0 explicit `NaN` values
- **Class Balance:** 500 negative (`65.1%`) vs. 268 positive (`34.9%`)
- **Evaluation Protocol:** Stratified 5-fold cross-validation (`shuffle=True, random_state=42`)
- **Preprocessing (fit strictly inside each CV fold to avoid data leakage, then fit on the full dataset for export):**
  1. Replace biologically impossible `0` values in `Glucose` (`117.0`), `BloodPressure` (`72.0`), `SkinThickness` (`29.0`), `Insulin` (`125.0`), and `BMI` (`32.3`) with non-zero training medians.
  2. Standardize all 8 features using `StandardScaler`.

---

## Evaluation Results (Stratified 5-Fold Cross-Validation, n = 768)

We compared Logistic Regression, Random Forest, and Gradient Boosting across both the default `0.50` cutoff and the `0.40` screening cutoff:

| Model | Threshold | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|-----------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.50 | 77.2% | 0.7261 | 0.5711 | 0.6358 | 0.8366 |
| Logistic Regression (Screening) | 0.40 | 75.9% | 0.6623 | 0.6642 | 0.6599 | 0.8366 |
| Random Forest | 0.50 | 76.0% | 0.6921 | 0.5671 | 0.6213 | 0.8397 |
| **Random Forest (Selected)** | **0.40** | **77.9%** | **0.6600** | **0.7725** | **0.7100** | **0.8397** |
| Gradient Boosting | 0.50 | 76.3% | 0.6748 | 0.6268 | 0.6485 | 0.8262 |
| Gradient Boosting (Screening) | 0.40 | 75.4% | 0.6342 | 0.6976 | 0.6633 | 0.8262 |

### Why Random Forest (0.40 Threshold) Was Selected
- Achieved the highest **5-fold ROC-AUC (`0.8397` / `0.84`)**, well above the `> 0.80` project target.
- Using the `0.40` screening cutoff (which matches the API's `"moderate"` risk threshold) raises **Recall** from `56.7%` to `77.3%`, boosts **F1 Score** to **`0.7100` (`0.71`)**, and achieves **`77.9%` (`0.78`)** accuracy — reducing missed high-risk cases on this imbalanced dataset.

---

## Known Limitations & Biases

1. **Narrow Training Population:** The original NIDDK dataset only includes female patients of Pima Indian heritage aged 21 and older. Risk estimates may not generalize equally well to other genders, ages, or ethnic groups.
2. **Small Dataset Size:** Only 768 total rows, so metric estimates carry statistical variance.
3. **High Missingness in Lab Columns:** `Insulin` has `374` zeros (`48.7%`) and `SkinThickness` has `227` zeros (`29.6%`) replaced by medians. Entering `0` for unknown values falls back to the median, which reduces individual sensitivity for those fields.
4. **Static Population Model:** Does not incorporate diet, physical activity, medications, or longitudinal blood sugar trends (e.g., HbA1c).
5. **AI Explanation Behavior:** Live Gemini explanations require a valid `GEMINI_API_KEY`; when missing or invalid, **What This Means** and **Recommended Precautions** stay blank while the ML prediction and medical disclaimer still return.
