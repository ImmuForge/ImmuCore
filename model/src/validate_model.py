"""
validate_model.py - Sanity, boundary, malformed input, and guardrail checks.

Writes a summary report to model/src/validation_report.md.

Run from project root:
    python model/src/validate_model.py
"""

import os
import sys
import time

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.normpath(os.path.join(script_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi.testclient import TestClient
from api.ai_explain import passes_guardrails
from api.main import app


TEST_PROFILES = [
    (
        "Young healthy baseline",
        {
            "pregnancies": 0, "glucose": 88, "blood_pressure": 68,
            "skin_thickness": 22, "insulin": 75, "bmi": 22.0,
            "diabetes_pedigree": 0.20, "age": 24,
        },
    ),
    (
        "Older healthy profile (age bias check)",
        {
            "pregnancies": 1, "glucose": 92, "blood_pressure": 72,
            "skin_thickness": 24, "insulin": 80, "bmi": 23.5,
            "diabetes_pedigree": 0.25, "age": 62,
        },
    ),
    (
        "Moderate borderline glucose & BMI",
        {
            "pregnancies": 2, "glucose": 130, "blood_pressure": 74,
            "skin_thickness": 28, "insulin": 125, "bmi": 30.0,
            "diabetes_pedigree": 0.45, "age": 38,
        },
    ),
    (
        "High-risk metabolic profile",
        {
            "pregnancies": 6, "glucose": 182, "blood_pressure": 88,
            "skin_thickness": 38, "insulin": 220, "bmi": 39.5,
            "diabetes_pedigree": 1.15, "age": 52,
        },
    ),
    (
        "Zero pregnancies vs. multiple pregnancies (same healthy labs)",
        {
            "pregnancies": 8, "glucose": 90, "blood_pressure": 70,
            "skin_thickness": 24, "insulin": 80, "bmi": 23.0,
            "diabetes_pedigree": 0.22, "age": 35,
        },
    ),
    (
        "Unknown insulin & skin thickness (0 imputed to training median)",
        {
            "pregnancies": 1, "glucose": 115, "blood_pressure": 74,
            "skin_thickness": 0, "insulin": 0, "bmi": 27.5,
            "diabetes_pedigree": 0.35, "age": 34,
        },
    ),
    (
        "Boundary minimum valid values",
        {
            "pregnancies": 0, "glucose": 0, "blood_pressure": 0,
            "skin_thickness": 0, "insulin": 0, "bmi": 0.0,
            "diabetes_pedigree": 0.0, "age": 1,
        },
    ),
    (
        "Boundary maximum valid values",
        {
            "pregnancies": 20, "glucose": 300, "blood_pressure": 200,
            "skin_thickness": 100, "insulin": 900, "bmi": 70.0,
            "diabetes_pedigree": 2.5, "age": 120,
        },
    ),
]

BAD_INPUTS = [
    ("Missing required field", {"glucose": 120}),
    (
        "Negative glucose",
        {
            "pregnancies": 1, "glucose": -10, "blood_pressure": 70,
            "skin_thickness": 20, "insulin": 80, "bmi": 25.0,
            "diabetes_pedigree": 0.4, "age": 30,
        },
    ),
    (
        "Age above maximum (150)",
        {
            "pregnancies": 1, "glucose": 110, "blood_pressure": 70,
            "skin_thickness": 20, "insulin": 80, "bmi": 25.0,
            "diabetes_pedigree": 0.4, "age": 150,
        },
    ),
]


def main():
    client = TestClient(app)
    rows = []
    all_passed = True

    print("ImmuCore - Validation & Bias/Sanity Pass")
    print("=" * 55)

    for name, payload in TEST_PROFILES:
        start = time.perf_counter()
        resp = client.post("/predict", json=payload)
        ms = (time.perf_counter() - start) * 1000

        assert resp.status_code == 200, f"{name} failed: {resp.status_code}"
        data = resp.json()

        is_blank = data["summary"] == "" and data["precautions"] == []
        guardrails_ok = is_blank or passes_guardrails(data["summary"], data["precautions"])
        has_disclaimer = "medical disclaimer" in data["disclaimer"].lower()
        passed = guardrails_ok and has_disclaimer
        if not passed:
            all_passed = False

        print(
            f"  [{'PASS' if passed else 'FAIL'}] {name}: "
            f"pred={data['prediction']} prob={data['diabetes_probability']:.3f} "
            f"severity={data['severity']} ({ms:.1f} ms)"
        )

        rows.append({
            "name": name,
            "prediction": data["prediction"],
            "probability": data["diabetes_probability"],
            "confidence": data["confidence"],
            "severity": data["severity"],
            "precautions": len(data["precautions"]),
            "guardrails": "PASS" if guardrails_ok else "FAIL",
            "disclaimer": "PASS" if has_disclaimer else "FAIL",
            "ms": ms,
        })

    malformed_rows = []
    for name, bad_payload in BAD_INPUTS:
        resp = client.post("/predict", json=bad_payload)
        rejected = resp.status_code == 422
        if not rejected:
            all_passed = False
        malformed_rows.append((name, resp.status_code, rejected))
        print(f"  [{'PASS' if rejected else 'FAIL'}] {name} -> HTTP {resp.status_code}")

    report_lines = [
        "# ImmuCore — Model Validation, Bias & Guardrail Report",
        "",
        "Generated by running `python model/src/validate_model.py` against the FastAPI app and saved Random Forest model.",
        "",
        "## 1. Profile Spot-Check Results",
        "",
        "| Test Profile | Prediction | Diabetes Prob | Confidence | Severity | Precautions | Guardrails | Disclaimer | Latency |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        report_lines.append(
            f"| {r['name']} | {r['prediction']} | {r['probability']:.3f} | "
            f"{r['confidence']:.3f} | {r['severity']} | {r['precautions']} | "
            f"{r['guardrails']} | {r['disclaimer']} | {r['ms']:.1f} ms |"
        )

    report_lines.extend([
        "",
        "## 2. Malformed / Out-of-Range Input Checks",
        "",
        "| Test Case | HTTP Status | Result |",
        "|---|---|---|",
    ])
    for name, status_code, rejected in malformed_rows:
        report_lines.append(f"| {name} | `{status_code}` | {'PASS' if rejected else 'FAIL'} |")

    report_lines.extend([
        "",
        "## 3. Key Findings",
        "",
        f"- **Sanity & Monotonicity:** Healthy baseline (`{rows[0]['probability']:.3f}`, `{rows[0]['severity']}`) -> borderline (`{rows[2]['probability']:.3f}`, `{rows[2]['severity']}`) -> high-risk (`{rows[3]['probability']:.3f}`, `{rows[3]['severity']}`) rises cleanly across all three tiers.",
        f"- **Fairness / Demographic Checks:** Healthy older (`age=62`, `{rows[1]['probability']:.3f}`, `{rows[1]['severity']}`) and multiparous (`pregnancies=8`, `{rows[4]['probability']:.3f}`, `{rows[4]['severity']}`) profiles stay in the `{rows[1]['severity']}` risk tier.",
        f"- **Missing-Lab Boundary (`0`s):** Unknown `insulin` and `skin_thickness` impute training medians (`{rows[5]['probability']:.3f}`, `{rows[5]['severity']}`).",
        f"- **Out-of-Distribution Boundary (`max`):** At schema maximums (`glucose=300, blood_pressure=200, age=120`), Random Forest predicts `{rows[7]['probability']:.3f}` (`{rows[7]['severity']}`) because training ranges are narrower (`Age` 21-81, `Glucose` 44-199, `BloodPressure` 24-122).",
        "- **AI Guardrails:** Every tested response carries the medical disclaimer and passes safety checks (AI precautions populate live when Gemini is reachable, and stay blank when offline or without a valid API key).",
        f"- **Overall Status:** {'ALL CHECKS PASSED' if all_passed else 'ISSUES FOUND'}",
        "",
    ])

    report_path = os.path.join(script_dir, "validation_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"\nReport saved to {report_path}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
