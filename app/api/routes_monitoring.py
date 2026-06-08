"""Monitoring endpoints."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas.response_schema import (
    LatencySummaryResponse,
    PredictionSummaryResponse,
    RecentPredictionsResponse,
)
from app.services.monitoring_service import MonitoringService

router = APIRouter(prefix="/monitoring", tags=["Monitoring"])


@router.get("/prediction-summary", response_model=PredictionSummaryResponse)
def prediction_summary(db: Session = Depends(get_db)) -> PredictionSummaryResponse:
    return MonitoringService(db).prediction_summary()


@router.get("/recent-predictions", response_model=RecentPredictionsResponse)
def recent_predictions(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> RecentPredictionsResponse:
    return MonitoringService(db).recent_predictions(limit=limit)


@router.get("/latency-summary", response_model=LatencySummaryResponse)
def latency_summary(db: Session = Depends(get_db)) -> LatencySummaryResponse:
    return MonitoringService(db).latency_summary()
