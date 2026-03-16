"""
Pydantic response schemas for the Fashion Classifier API.
"""

from typing import List
from pydantic import BaseModel, Field


class Prediction(BaseModel):
    class_name: str = Field(..., alias="class", description="Clothing category label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Probability score")

    model_config = {"populate_by_name": True}


class PredictResponse(BaseModel):
    predictions: List[Prediction] = Field(..., description="Top-k predictions")
    top_prediction: str = Field(..., description="Highest-confidence class")
    confidence: float = Field(..., description="Confidence of top prediction")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
