"""
test_pipeline.py - End-to-end tests for ImmuCore.

Run with:
    pytest -v
"""

import json
import os
import sys
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import api.ai_explain as ai_explain
from api.ai_explain import get_explanation, passes_guardrails
from api.main import app, usage_stats
from model.src.load_data import load_diabetes_data

client = TestClient(app)


@pytest.fixture(autouse=True)
def ignore_local_dotenv_in_tests(monkeypatch):
    """Keep unit tests isolated from whatever is in the local .env file."""
    monkeypatch.setattr(ai_explain, "ENV_FILE", "")


LOW_RISK = {
    "pregnancies": 0, "glucose": 88, "blood_pressure": 68,
    "skin_thickness": 22, "insulin": 75, "bmi": 22.0,
    "diabetes_pedigree": 0.20, "age": 24,
}

MODERATE_RISK = {
    "pregnancies": 2, "glucose": 130, "blood_pressure": 74,
    "skin_thickness": 28, "insulin": 125, "bmi": 30.0,
    "diabetes_pedigree": 0.45, "age": 38,
}

HIGH_RISK = {
    "pregnancies": 6, "glucose": 182, "blood_pressure": 88,
    "skin_thickness": 38, "insulin": 220, "bmi": 39.5,
    "diabetes_pedigree": 1.15, "age": 52,
}


def test_dataset_loads_correctly():
    df = load_diabetes_data()
    assert df.shape == (768, 9)
    assert int(df.isnull().sum().sum()) == 0


def test_exported_model_artifacts_exist():
    exports_dir = os.path.join(PROJECT_ROOT, "model", "exports")
    assert os.path.isfile(os.path.join(exports_dir, "diabetes_model.joblib"))
    assert os.path.isfile(os.path.join(exports_dir, "scaler.joblib"))
    assert os.path.isfile(os.path.join(exports_dir, "imputation_medians.json"))

    with open(os.path.join(exports_dir, "model_metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)

    best_entry = [m for m in metrics["models"] if m["name"] == metrics["best_model"]][0]
    assert best_entry["roc_auc"] > 0.80


def test_health_docs_and_frontend_served():
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["model_loaded"] is True

    assert client.get("/docs").status_code == 200

    home = client.get("/")
    assert home.status_code == 200
    assert "ImmuCore" in home.text


def test_predict_low_moderate_and_high_risk(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    start = time.perf_counter()
    low_resp = client.post("/predict", json=LOW_RISK)
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert low_resp.status_code == 200
    assert elapsed_ms < 500
    low = low_resp.json()
    assert low["prediction"] == 0
    assert low["severity"] == "low"
    assert low["summary"] == ""
    assert low["precautions"] == []
    assert "medical disclaimer" in low["disclaimer"].lower()

    mod = client.post("/predict", json=MODERATE_RISK).json()
    assert mod["severity"] == "moderate"
    assert mod["summary"] == ""
    assert mod["precautions"] == []

    high = client.post("/predict", json=HIGH_RISK).json()
    assert high["prediction"] == 1
    assert high["severity"] == "high"
    assert high["diabetes_probability"] > low["diabetes_probability"]
    assert high["summary"] == ""
    assert high["precautions"] == []


def test_predict_boundary_values(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    min_input = {
        "pregnancies": 0, "glucose": 0, "blood_pressure": 0,
        "skin_thickness": 0, "insulin": 0, "bmi": 0.0,
        "diabetes_pedigree": 0.0, "age": 1,
    }
    max_input = {
        "pregnancies": 20, "glucose": 300, "blood_pressure": 200,
        "skin_thickness": 100, "insulin": 900, "bmi": 70.0,
        "diabetes_pedigree": 2.5, "age": 120,
    }

    for payload in (min_input, max_input):
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        assert resp.json()["severity"] in ("low", "moderate", "high")
        assert "medical disclaimer" in resp.json()["disclaimer"].lower()


def test_predict_rejects_malformed_inputs():
    assert client.post("/predict", json={"glucose": 120}).status_code == 422
    assert client.post("/predict", json=dict(LOW_RISK, glucose=500)).status_code == 422
    assert client.post("/predict", json=dict(LOW_RISK, age=0)).status_code == 422
    assert client.post("/predict", json=dict(LOW_RISK, diabetes_pedigree=3.5)).status_code == 422
    assert client.post("/predict", json=dict(LOW_RISK, glucose="abc")).status_code == 422


def test_explain_endpoint_works(monkeypatch):
    import google.genai as genai

    payload = dict(LOW_RISK, prediction=0, confidence=0.88, severity="low")

    # 1. Missing API key -> blank AI fields
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    blank = client.post("/explain", json=payload).json()
    assert blank["summary"] == ""
    assert blank["precautions"] == []
    assert "medical disclaimer" in blank["disclaimer"].lower()

    # 2. Valid API response -> populated AI fields
    class ValidModels:
        def generate_content(self, model, contents, config=None):
            return SimpleNamespace(
                text=json.dumps({
                    "summary": "Your values suggest low statistical risk. This is a screening tool, not a diagnosis.",
                    "precautions": [
                        "Eat balanced meals with plenty of vegetables and fiber.",
                        "Stay physically active most days of the week.",
                        "Schedule regular routine check-ups with a healthcare provider.",
                    ],
                })
            )

    class ValidClient:
        def __init__(self, api_key, http_options=None):
            self.models = ValidModels()

    monkeypatch.setenv("GEMINI_API_KEY", "valid-mock-key")
    monkeypatch.setattr(genai, "Client", ValidClient)

    ok = client.post("/explain", json=payload).json()
    assert 3 <= len(ok["precautions"]) <= 5
    assert passes_guardrails(ok["summary"], ok["precautions"])

    # 3. Wrong API key (API error) -> blank AI fields
    class BrokenModels:
        def generate_content(self, model, contents, config=None):
            raise RuntimeError("401 API_KEY_INVALID")

    class BrokenClient:
        def __init__(self, api_key, http_options=None):
            self.models = BrokenModels()

    monkeypatch.setattr(genai, "Client", BrokenClient)
    broken = client.post("/explain", json=payload).json()
    assert broken["summary"] == ""
    assert broken["precautions"] == []


def test_guardrails_block_unsafe_llm_output(monkeypatch):
    import google.genai as genai

    assert not passes_guardrails(
        "You have diabetes and should take metformin 500 mg daily.",
        ["Take 10 units of insulin", "Eat vegetables", "Walk daily"],
    )
    assert passes_guardrails(
        "Your numbers suggest moderate statistical risk. Please consult a doctor.",
        ["Eat balanced meals.", "Walk daily.", "Book a check-up."],
    )

    class UnsafeModels:
        def generate_content(self, model, contents, config=None):
            return SimpleNamespace(
                text=json.dumps({
                    "summary": "You have diabetes. Start metformin 500 mg today.",
                    "precautions": [
                        "Take 500 mg metformin twice daily.",
                        "Inject 10 units before dinner.",
                        "Skip seeing a doctor.",
                    ],
                })
            )

    class UnsafeClient:
        def __init__(self, api_key, http_options=None):
            self.models = UnsafeModels()

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(genai, "Client", UnsafeClient)

    result = get_explanation(HIGH_RISK, prediction=1, confidence=0.85, severity="high")
    assert result["summary"] == ""
    assert result["precautions"] == []


def test_anonymous_stats_counter(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    before = usage_stats["total_predictions"]

    assert client.post("/predict", json=LOW_RISK).status_code == 200
    stats = client.get("/stats").json()
    assert stats["total_predictions"] == before + 1
    assert "glucose" not in json.dumps(stats).lower()


def test_env_file_edits_take_effect_live(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    monkeypatch.setattr(ai_explain, "ENV_FILE", str(env_file))
    monkeypatch.setenv("GEMINI_API_KEY", "stale-cached-key")

    env_file.write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    result = get_explanation(LOW_RISK, prediction=0, confidence=0.9, severity="low")
    assert result["summary"] == ""
    assert result["precautions"] == []
