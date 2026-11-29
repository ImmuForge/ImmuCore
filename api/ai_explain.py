"""
ai_explain.py - Generate plain-language explanations with Google Gemini.

If the API key is missing, invalid, fails, or produces unsafe medical claims,
this returns blank summary and precautions so the rest of the app still works.
"""

import json
import os
import re
import sys

from dotenv import dotenv_values

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.normpath(os.path.join(script_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from model.src.prompt_template import PROMPT_TEMPLATE

ENV_FILE = os.path.join(project_root, ".env")
PLACEHOLDER_KEYS = {"your_gemini_api_key_here", "your_api_key_here", ""}

BANNED_DIAGNOSIS_PHRASES = [
    "you have diabetes",
    "you are diabetic",
    "you definitely have",
    "you do not have diabetes",
    "you don't have diabetes",
    "diagnosed with diabetes",
    "confirms diabetes",
]

BANNED_MEDICATION_WORDS = [
    "metformin",
    "glipizide",
    "glyburide",
    "ozempic",
    "mounjaro",
    "prescribe",
    "prescription",
    "dosage",
    "insulin injection",
    "insulin dose",
]


def format_input_values(input_values):
    """Format the 8 health numbers as readable bullet lines."""
    skin = input_values.get("skin_thickness", 0)
    insulin = input_values.get("insulin", 0)
    skin_text = "Not provided (0)" if skin == 0 else f"{skin} mm"
    insulin_text = "Not provided (0)" if insulin == 0 else f"{insulin} uU/mL"

    lines = [
        f"- Pregnancies: {input_values.get('pregnancies', 0)}",
        f"- Glucose: {input_values.get('glucose', 0)} mg/dL",
        f"- Blood Pressure: {input_values.get('blood_pressure', 0)} mm Hg",
        f"- Skin Thickness: {skin_text}",
        f"- Insulin: {insulin_text}",
        f"- BMI: {input_values.get('bmi', 0)} kg/m^2",
        f"- Diabetes Pedigree Function: {input_values.get('diabetes_pedigree', 0)}",
        f"- Age: {input_values.get('age', 0)} years",
    ]
    return "\n".join(lines)


def passes_guardrails(summary, precautions):
    """Verify the AI response has 3-5 precautions and no diagnosis or drug advice."""
    if not isinstance(summary, str) or not summary.strip():
        return False

    if not isinstance(precautions, list) or not (3 <= len(precautions) <= 5):
        return False

    for item in precautions:
        if not isinstance(item, str) or not item.strip():
            return False

    combined = (summary + " " + " ".join(precautions)).lower()

    for phrase in BANNED_DIAGNOSIS_PHRASES:
        if phrase in combined:
            return False

    for word in BANNED_MEDICATION_WORDS:
        if word in combined:
            return False

    # Ignore normal lab unit "mg/dl", then reject dosage amounts like "500 mg" or "10 units"
    text_no_units = combined.replace("mg/dl", "")
    if re.search(r"\b\d+(\.\d+)?\s*(mg|mcg|iu|units|pills|tablets)\b", text_no_units):
        return False

    return True


def get_blank_explanation(severity):
    """Return empty AI fields when the API key is missing, invalid, or blocked."""
    return {
        "severity": severity,
        "summary": "",
        "precautions": [],
    }


def clean_json_response(raw_text):
    """Remove ```json ... ``` markdown fences if Gemini includes them."""
    text = raw_text.strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]

    if text.endswith("```"):
        text = text[:-3]

    return text.strip()


def get_env_setting(name, default=""):
    """Read .env live if present (so edits take effect right away), else os.getenv."""
    if ENV_FILE and os.path.isfile(ENV_FILE):
        env_values = dotenv_values(ENV_FILE)
        if name in env_values:
            return (env_values.get(name) or "").strip()

    return os.getenv(name, default).strip()


def get_explanation(input_values, prediction, confidence, severity):
    """Call Gemini for a plain-language summary and tailored precautions."""
    if severity not in ("low", "moderate", "high"):
        severity = "moderate"

    api_key = get_env_setting("GEMINI_API_KEY")
    if api_key in PLACEHOLDER_KEYS:
        return get_blank_explanation(severity)

    try:
        from google import genai

        client = genai.Client(
            api_key=api_key,
            http_options={"timeout": 10000, "retry_options": {"attempts": 1}},
        )
        model_name = get_env_setting("GEMINI_MODEL", "gemini-3.5-flash-lite")
        if not model_name:
            model_name = "gemini-3.5-flash-lite"

        prompt = PROMPT_TEMPLATE.format(
            input_values=format_input_values(input_values),
            prediction=prediction,
            confidence=f"{confidence:.0%}",
            severity=severity,
        )

        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "temperature": 0.7,
            },
        )

        parsed = json.loads(clean_json_response(response.text or ""))
        summary = parsed.get("summary", "").strip()
        precautions = parsed.get("precautions", [])

        if not passes_guardrails(summary, precautions):
            print("WARNING: AI output did not pass guardrails. Leaving explanation blank.")
            return get_blank_explanation(severity)

        clean_precautions = []
        for item in precautions:
            clean_precautions.append(item.strip())

        return {
            "severity": severity,
            "summary": summary,
            "precautions": clean_precautions,
        }

    except Exception as err:
        print(f"WARNING: Gemini API call failed ({err}). Leaving explanation blank.")
        return get_blank_explanation(severity)
