"""
main.py - FastAPI backend for ImmuCore.

Loads the trained Random Forest model, scaler, and medians at startup,
serves prediction/explanation endpoints, and hosts the web frontend at "/".

Run locally from project root:
    uvicorn api.main:app --reload --port 8000
"""

import json
import os
import time

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.ai_explain import get_explanation
from api.schemas import (
    ExplainRequest,
    ExplainResponse,
    HealthInput,
    PredictionResponse,
)

DISCLAIMER = (
    "Medical Disclaimer: ImmuCore predicts statistical risk from a model trained "
    "on the Pima Indians Diabetes Dataset for educational purposes only. It is NOT "
    "a diagnostic device and does NOT replace professional medical evaluation. "
    "Always consult a qualified healthcare professional for medical advice, "
    "diagnosis, or treatment."
)

DEFAULT_MEDIANS = {
    "Glucose": 117.0,
    "BloodPressure": 72.0,
    "SkinThickness": 29.0,
    "Insulin": 125.0,
    "BMI": 32.3,
}

# Load model artifacts once when the server starts
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.normpath(os.path.join(script_dir, ".."))
exports_dir = os.path.join(project_root, "model", "exports")
web_dir = os.path.join(project_root, "web")

try:
    model = joblib.load(os.path.join(exports_dir, "diabetes_model.joblib"))
except Exception as err:
    print(f"WARNING: Could not load model ({err})")
    model = None

try:
    scaler = joblib.load(os.path.join(exports_dir, "scaler.joblib"))
except Exception as err:
    print(f"WARNING: Could not load scaler ({err})")
    scaler = None

try:
    with open(os.path.join(exports_dir, "imputation_medians.json"), "r", encoding="utf-8") as f:
        imputation_medians = json.load(f)
except Exception:
    imputation_medians = DEFAULT_MEDIANS.copy()

# Anonymous counter (no user inputs saved) + simple per-IP rate limit
usage_stats = {
    "total_predictions": 0,
    "explain_calls": 0,
    "severity_counts": {"low": 0, "moderate": 0, "high": 0},
}

RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))
request_times_by_ip = {}


def check_rate_limit(request: Request):
    """Block clients exceeding RATE_LIMIT_PER_MINUTE requests in the last 60 seconds."""
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()

    previous_times = request_times_by_ip.get(client_ip, [])
    recent_times = [t for t in previous_times if (now - t) < 60]

    if len(recent_times) >= RATE_LIMIT_PER_MINUTE:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a minute and try again.",
        )

    recent_times.append(now)
    request_times_by_ip[client_ip] = recent_times


def build_input_dict(data: HealthInput):
    """Convert HealthInput into a plain dictionary."""
    return {
        "pregnancies": data.pregnancies,
        "glucose": data.glucose,
        "blood_pressure": data.blood_pressure,
        "skin_thickness": data.skin_thickness,
        "insulin": data.insulin,
        "bmi": data.bmi,
        "diabetes_pedigree": data.diabetes_pedigree,
        "age": data.age,
    }


def prepare_features(data: HealthInput):
    """Replace unknown 0 values with training medians and scale all 8 features."""
    glucose = imputation_medians["Glucose"] if data.glucose == 0 else data.glucose
    bp = imputation_medians["BloodPressure"] if data.blood_pressure == 0 else data.blood_pressure
    skin = imputation_medians["SkinThickness"] if data.skin_thickness == 0 else data.skin_thickness
    insulin = imputation_medians["Insulin"] if data.insulin == 0 else data.insulin
    bmi = imputation_medians["BMI"] if data.bmi == 0 else data.bmi

    features = np.array(
        [[data.pregnancies, glucose, bp, skin, insulin, bmi, data.diabetes_pedigree, data.age]],
        dtype=float,
    )
    return scaler.transform(features)


def get_severity_level(diabetes_probability):
    """Map diabetes probability to low, moderate, or high risk."""
    if diabetes_probability >= 0.70:
        return "high"
    if diabetes_probability >= 0.40:
        return "moderate"
    return "low"


app = FastAPI(
    title="ImmuCore API",
    description="ML-powered diabetes risk prediction API with AI-generated precautions",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    """Check if the server and ML model are ready."""
    return {
        "status": "ok",
        "model_loaded": model is not None and scaler is not None,
    }


@app.get("/stats")
def get_stats():
    """Return anonymous prediction counts (no personal data)."""
    return usage_stats


@app.post("/predict", response_model=PredictionResponse)
def predict(data: HealthInput, request: Request):
    """Run ML diabetes risk prediction and generate an AI explanation."""
    check_rate_limit(request)

    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not loaded. Run python model/src/train_model.py first.",
        )

    scaled_features = prepare_features(data)
    probabilities = model.predict_proba(scaled_features)[0]
    diabetes_probability = float(probabilities[1])

    # Screening cutoff of 0.40 matches our moderate-risk tier
    prediction = 1 if diabetes_probability >= 0.40 else 0
    confidence = float(probabilities[prediction])
    severity = get_severity_level(diabetes_probability)

    input_values = build_input_dict(data)
    ai_result = get_explanation(input_values, prediction, confidence, severity)

    usage_stats["total_predictions"] += 1
    usage_stats["severity_counts"][severity] += 1

    return PredictionResponse(
        prediction=prediction,
        confidence=round(confidence, 4),
        diabetes_probability=round(diabetes_probability, 4),
        severity=severity,
        summary=ai_result["summary"],
        precautions=ai_result["precautions"],
        disclaimer=DISCLAIMER,
    )


@app.post("/explain", response_model=ExplainResponse)
def explain(data: ExplainRequest, request: Request):
    """Generate a plain-language summary and precautions for a given prediction."""
    check_rate_limit(request)

    input_values = build_input_dict(data)
    ai_result = get_explanation(
        input_values,
        data.prediction,
        data.confidence,
        data.severity,
    )

    usage_stats["explain_calls"] += 1

    return ExplainResponse(
        severity=ai_result["severity"],
        summary=ai_result["summary"],
        precautions=ai_result["precautions"],
        disclaimer=DISCLAIMER,
    )


# Mount static frontend last so API routes take priority
if os.path.isdir(web_dir):
    app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
