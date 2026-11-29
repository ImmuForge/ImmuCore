# ImmuCore — Model & API Input Schema

This document lists the exact input features, data types, valid ranges, and preprocessing rules used by both the trained ML model and the FastAPI endpoints (`/predict` and `/explain`).

---

## 1. Input Features (Exact Model Order)

The model expects the 8 numeric features in this exact order:

| # | API Field Name | Dataset Column | Type | Valid Range | Unit / Meaning | Zero Handling |
|---|----------------|----------------|------|-------------|----------------|---------------|
| 1 | `pregnancies` | `Pregnancies` | `int` | `0` – `20` | Number of pregnancies (enter `0` if none or male) | `0` is kept as valid |
| 2 | `glucose` | `Glucose` | `float` | `0` – `300` | Plasma glucose concentration (2-hr oral GTT, mg/dL) | `0` → imputed to `117.0` |
| 3 | `blood_pressure` | `BloodPressure` | `float` | `0` – `200` | Diastolic blood pressure (mm Hg) | `0` → imputed to `72.0` |
| 4 | `skin_thickness` | `SkinThickness` | `float` | `0` – `100` | Triceps skinfold thickness (mm) | `0` → imputed to `29.0` |
| 5 | `insulin` | `Insulin` | `float` | `0` – `900` | 2-hour serum insulin (μU/mL) | `0` → imputed to `125.0` |
| 6 | `bmi` | `BMI` | `float` | `0` – `70` | Body Mass Index (kg/m²) | `0` → imputed to `32.3` |
| 7 | `diabetes_pedigree` | `DiabetesPedigreeFunction` | `float` | `0.0` – `2.5` | Diabetes pedigree family-history score | `0` is kept as valid |
| 8 | `age` | `Age` | `int` | `1` – `120` | Age in years | N/A (`>= 1`) |

> **Why are some `0`s imputed?**
> In the Pima Indians Diabetes dataset, `0` in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` represents a missing measurement rather than an actual reading of zero. Any `0` entered for those fields is automatically replaced with the training-set median (saved in `model/exports/imputation_medians.json`) before scaling with `StandardScaler`.

---

## 2. Example JSON Request (`POST /predict`)

```json
{
  "pregnancies": 2,
  "glucose": 120,
  "blood_pressure": 70,
  "skin_thickness": 30,
  "insulin": 85,
  "bmi": 28.5,
  "diabetes_pedigree": 0.45,
  "age": 35
}
```

---

## 3. Output Schema (`POST /predict`)

| Field | Type | Description |
|-------|------|-------------|
| `prediction` | `int` | `0` = lower risk class, `1` = higher risk class |
| `confidence` | `float` | Model probability for the predicted class (`0.0` – `1.0`) |
| `diabetes_probability` | `float` | Predicted probability of class `1` (`0.0` – `1.0`) |
| `severity` | `string` | `"low"` (`< 0.40`), `"moderate"` (`0.40` – `0.69`), or `"high"` (`>= 0.70`) |
| `summary` | `string` | Plain-language summary from Gemini (or safe built-in fallback) |
| `precautions` | `list[string]` | 3–5 general lifestyle precautions |
| `disclaimer` | `string` | Always-present medical disclaimer |
