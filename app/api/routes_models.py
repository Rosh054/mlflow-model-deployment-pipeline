"""Model metadata endpoints."""

from fastapi import APIRouter, HTTPException

from app.config import settings
from app.core.model_loader import model_loader
from app.schemas.response_schema import ModelInfoResponse, ModelMetricsResponse
from ml.features.preprocessing import FEATURE_COLUMNS

router = APIRouter(prefix="/model", tags=["Model"])


@router.get("/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    try:
        model_loader.load()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    metadata = model_loader.metadata
    return ModelInfoResponse(
        model_name=metadata.get("model_name", "unknown"),
        version=metadata.get("version", settings.model_version),
        run_id=metadata.get("run_id"),
        feature_columns=FEATURE_COLUMNS,
        primary_metric=metadata.get("primary_metric", "f1"),
    )


@router.get("/metrics", response_model=ModelMetricsResponse)
def model_metrics() -> ModelMetricsResponse:
    try:
        model_loader.load()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    metadata = model_loader.metadata
    return ModelMetricsResponse(
        version=metadata.get("version", settings.model_version),
        metrics=metadata.get("metrics", {}),
        model_name=metadata.get("model_name"),
    )
