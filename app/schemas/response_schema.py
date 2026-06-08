"""Pydantic schemas for API responses."""

from datetime import datetime

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    service: str
    environment: str


class ReadyResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None


class PredictionResponse(BaseModel):
    request_id: str
    predicted_class: int
    predicted_label: str
    predicted_probability: float
    model_version: str
    latency_ms: float


class BatchPredictionItem(BaseModel):
    predicted_class: int
    predicted_label: str
    predicted_probability: float


class BatchPredictionResponse(BaseModel):
    request_id: str
    predictions: list[BatchPredictionItem]
    model_version: str
    latency_ms: float


class ModelInfoResponse(BaseModel):
    model_name: str
    version: str
    run_id: str | None = None
    feature_columns: list[str]
    primary_metric: str


class ModelMetricsResponse(BaseModel):
    version: str
    metrics: dict[str, float]
    model_name: str | None = None


class PredictionSummaryResponse(BaseModel):
    total_predictions: int
    average_latency_ms: float
    average_churn_probability: float
    class_distribution: dict[str, int]
    error_count: int


class RecentPredictionItem(BaseModel):
    request_id: str
    timestamp: datetime
    predicted_class: int
    predicted_probability: float
    latency_ms: float


class RecentPredictionsResponse(BaseModel):
    predictions: list[RecentPredictionItem]
    count: int


class LatencySummaryResponse(BaseModel):
    average_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p95_ms: float
    sample_count: int
