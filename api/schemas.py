"""
schemas.py — Pydantic Models for ImmuCore API
===============================================

This file defines the shapes of the JSON data that our API accepts and returns.
FastAPI uses these models to automatically validate user input and generate
interactive documentation at /docs.
"""

from typing import Literal
from pydantic import BaseModel, Field


class HealthInput(BaseModel):
    """The 8 health fields the user sends for a diabetes risk prediction."""

    pregnancies: int = Field(
        ..., ge=0, le=20, description="Number of pregnancies (0 to 20)"
    )
    glucose: float = Field(
        ..., ge=0, le=300, description="Plasma glucose concentration in mg/dL (0 if unknown)"
    )
    blood_pressure: float = Field(
        ..., ge=0, le=200, description="Diastolic blood pressure in mm Hg (0 if unknown)"
    )
    skin_thickness: float = Field(
        ..., ge=0, le=100, description="Triceps skin fold thickness in mm (0 if unknown)"
    )
    insulin: float = Field(
        ..., ge=0, le=900, description="2-Hour serum insulin in mu U/ml (0 if unknown)"
    )
    bmi: float = Field(
        ..., ge=0, le=70, description="Body mass index in kg/m^2 (0 if unknown)"
    )
    diabetes_pedigree: float = Field(
        ..., ge=0, le=2.5, description="Diabetes pedigree family-history score (0.0 to 2.5)"
    )
    age: int = Field(
        ..., ge=1, le=120, description="Age in years (1 to 120)"
    )


class PredictionResponse(BaseModel):
    """Full response returned by POST /predict."""

    prediction: int
    confidence: float
    diabetes_probability: float
    severity: Literal["low", "moderate", "high"]
    summary: str
    precautions: list[str]
    disclaimer: str


class ExplainRequest(HealthInput):
    """Input for POST /explain — health measurements plus the model's prediction."""

    prediction: int = Field(
        ..., ge=0, le=1, description="Predicted class from the ML model (0 or 1)"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Model confidence score (0.0 to 1.0)"
    )
    severity: Literal["low", "moderate", "high"] = Field(
        ..., description="Assigned risk tier: low, moderate, or high"
    )


class ExplainResponse(BaseModel):
    """Response returned by POST /explain."""

    severity: Literal["low", "moderate", "high"]
    summary: str
    precautions: list[str]
    disclaimer: str
