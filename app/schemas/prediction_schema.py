"""Pydantic schemas for prediction requests."""

from typing import Literal

from pydantic import BaseModel, Field


class PredictionFeatures(BaseModel):
    tenure_months: int = Field(..., ge=1, le=120, description="Months subscribed")
    monthly_charges: float = Field(..., ge=0, description="Monthly bill amount")
    total_charges: float = Field(..., ge=0, description="Total charges to date")
    contract_type: Literal["Month-to-month", "One year", "Two year"]
    payment_method: Literal[
        "Electronic check", "Mailed check", "Bank transfer", "Credit card"
    ]
    internet_service: Literal["DSL", "Fiber optic", "None"]
    support_tickets: int = Field(..., ge=0, le=50)
    late_payments: int = Field(..., ge=0, le=20)
    usage_gb: float = Field(..., ge=0, description="Monthly data usage in GB")


class PredictionRequest(BaseModel):
    features: PredictionFeatures


class BatchPredictionRequest(BaseModel):
    instances: list[PredictionFeatures] = Field(..., min_length=1, max_length=100)
