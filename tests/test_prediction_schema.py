"""Prediction schema validation tests."""

import pytest
from pydantic import ValidationError

from app.schemas.prediction_schema import (
    BatchPredictionRequest,
    PredictionFeatures,
    PredictionRequest,
)


def test_valid_prediction_features():
    features = PredictionFeatures(
        tenure_months=12,
        monthly_charges=65.5,
        total_charges=786.0,
        contract_type="Month-to-month",
        payment_method="Electronic check",
        internet_service="Fiber optic",
        support_tickets=2,
        late_payments=1,
        usage_gb=100.0,
    )
    assert features.tenure_months == 12


def test_invalid_contract_type():
    with pytest.raises(ValidationError):
        PredictionFeatures(
            tenure_months=12,
            monthly_charges=65.5,
            total_charges=786.0,
            contract_type="Invalid",
            payment_method="Electronic check",
            internet_service="Fiber optic",
            support_tickets=2,
            late_payments=1,
            usage_gb=100.0,
        )


def test_negative_monthly_charges_rejected():
    with pytest.raises(ValidationError):
        PredictionFeatures(
            tenure_months=12,
            monthly_charges=-10.0,
            total_charges=786.0,
            contract_type="Month-to-month",
            payment_method="Electronic check",
            internet_service="Fiber optic",
            support_tickets=2,
            late_payments=1,
            usage_gb=100.0,
        )


def test_prediction_request_wrapper():
    request = PredictionRequest(
        features=PredictionFeatures(
            tenure_months=24,
            monthly_charges=50.0,
            total_charges=1200.0,
            contract_type="One year",
            payment_method="Bank transfer",
            internet_service="DSL",
            support_tickets=0,
            late_payments=0,
            usage_gb=80.0,
        )
    )
    assert request.features.contract_type == "One year"


def test_batch_prediction_min_length():
    with pytest.raises(ValidationError):
        BatchPredictionRequest(instances=[])
