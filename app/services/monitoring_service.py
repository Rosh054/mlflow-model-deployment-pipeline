"""Monitoring service for prediction analytics."""


import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.database import PredictionLog
from app.schemas.response_schema import (
    LatencySummaryResponse,
    PredictionSummaryResponse,
    RecentPredictionItem,
    RecentPredictionsResponse,
)

CHURN_LABELS = {0: "no_churn", 1: "churn"}


class MonitoringService:
    def __init__(self, db: Session) -> None:
        self.db = db

    def prediction_summary(self) -> PredictionSummaryResponse:
        total = self.db.query(func.count(PredictionLog.id)).scalar() or 0
        error_count = (
            self.db.query(func.count(PredictionLog.id))
            .filter(PredictionLog.error.isnot(None))
            .scalar()
            or 0
        )

        avg_latency = self.db.query(func.avg(PredictionLog.latency_ms)).scalar() or 0.0
        avg_proba = (
            self.db.query(func.avg(PredictionLog.predicted_probability))
            .filter(PredictionLog.error.is_(None))
            .scalar()
            or 0.0
        )

        rows = (
            self.db.query(PredictionLog.predicted_class)
            .filter(PredictionLog.error.is_(None))
            .all()
        )
        distribution: dict[str, int] = {"no_churn": 0, "churn": 0}
        for (pred_class,) in rows:
            if pred_class in CHURN_LABELS:
                distribution[CHURN_LABELS[pred_class]] += 1

        return PredictionSummaryResponse(
            total_predictions=total,
            average_latency_ms=round(float(avg_latency), 2),
            average_churn_probability=round(float(avg_proba), 4),
            class_distribution=distribution,
            error_count=error_count,
        )

    def recent_predictions(self, limit: int = 20) -> RecentPredictionsResponse:
        rows = (
            self.db.query(PredictionLog)
            .filter(PredictionLog.error.is_(None))
            .order_by(PredictionLog.timestamp.desc())
            .limit(limit)
            .all()
        )
        items = [
            RecentPredictionItem(
                request_id=r.request_id,
                timestamp=r.timestamp,
                predicted_class=r.predicted_class,
                predicted_probability=r.predicted_probability,
                latency_ms=r.latency_ms,
            )
            for r in rows
        ]
        return RecentPredictionsResponse(predictions=items, count=len(items))

    def latency_summary(self) -> LatencySummaryResponse:
        latencies = [
            row[0]
            for row in self.db.query(PredictionLog.latency_ms)
            .filter(PredictionLog.error.is_(None))
            .all()
        ]

        if not latencies:
            return LatencySummaryResponse(
                average_ms=0.0,
                min_ms=0.0,
                max_ms=0.0,
                p50_ms=0.0,
                p95_ms=0.0,
                sample_count=0,
            )

        arr = np.array(latencies)
        return LatencySummaryResponse(
            average_ms=round(float(np.mean(arr)), 2),
            min_ms=round(float(np.min(arr)), 2),
            max_ms=round(float(np.max(arr)), 2),
            p50_ms=round(float(np.percentile(arr, 50)), 2),
            p95_ms=round(float(np.percentile(arr, 95)), 2),
            sample_count=len(arr),
        )
