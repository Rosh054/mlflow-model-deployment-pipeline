"""Prediction service with logging."""

import time
from uuid import uuid4

from sqlalchemy.orm import Session

from app.config import settings
from app.core.database import log_prediction
from app.core.model_loader import model_loader
from app.schemas.prediction_schema import BatchPredictionRequest, PredictionRequest
from app.schemas.response_schema import (
    BatchPredictionItem,
    BatchPredictionResponse,
    PredictionResponse,
)

CHURN_LABELS = {0: "no_churn", 1: "churn"}


class PredictionService:
    def __init__(self, db: Session) -> None:
        self.db = db

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        request_id = str(uuid4())
        features = request.features.model_dump()
        start = time.perf_counter()

        try:
            pred_class, proba = model_loader.predict(features)
            latency_ms = (time.perf_counter() - start) * 1000

            log_prediction(
                db=self.db,
                request_id=request_id,
                input_features=features,
                predicted_class=pred_class,
                predicted_probability=proba,
                model_version=settings.model_version,
                latency_ms=latency_ms,
            )

            return PredictionResponse(
                request_id=request_id,
                predicted_class=pred_class,
                predicted_label=CHURN_LABELS[pred_class],
                predicted_probability=round(proba, 4),
                model_version=settings.model_version,
                latency_ms=round(latency_ms, 2),
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000
            log_prediction(
                db=self.db,
                request_id=request_id,
                input_features=features,
                predicted_class=-1,
                predicted_probability=0.0,
                model_version=settings.model_version,
                latency_ms=latency_ms,
                error=str(exc),
            )
            raise

    def predict_batch(self, request: BatchPredictionRequest) -> BatchPredictionResponse:
        request_id = str(uuid4())
        features_list = [inst.model_dump() for inst in request.instances]
        start = time.perf_counter()

        results = model_loader.predict_batch(features_list)
        latency_ms = (time.perf_counter() - start) * 1000
        per_item_latency = latency_ms / len(features_list)

        predictions = []
        for features, (pred_class, proba) in zip(features_list, results):
            log_prediction(
                db=self.db,
                request_id=str(uuid4()),
                input_features=features,
                predicted_class=pred_class,
                predicted_probability=proba,
                model_version=settings.model_version,
                latency_ms=per_item_latency,
            )
            predictions.append(
                BatchPredictionItem(
                    predicted_class=pred_class,
                    predicted_label=CHURN_LABELS[pred_class],
                    predicted_probability=round(proba, 4),
                )
            )

        return BatchPredictionResponse(
            request_id=request_id,
            predictions=predictions,
            model_version=settings.model_version,
            latency_ms=round(latency_ms, 2),
        )
