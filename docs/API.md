# API Reference

Base URL: `http://localhost:8000`

Interactive docs: `http://localhost:8000/docs`

## Health

### `GET /health`

Returns service health status.

```json
{
  "status": "healthy",
  "service": "mlflow-model-deployment-pipeline",
  "environment": "development"
}
```

### `GET /ready`

Returns readiness including model load status.

```json
{
  "status": "ready",
  "model_loaded": true,
  "model_version": "1.0.0"
}
```

## Prediction

### `POST /predict`

Single churn prediction.

**Request:**

```json
{
  "features": {
    "tenure_months": 12,
    "monthly_charges": 65.5,
    "total_charges": 786.0,
    "contract_type": "Month-to-month",
    "payment_method": "Electronic check",
    "internet_service": "Fiber optic",
    "support_tickets": 3,
    "late_payments": 2,
    "usage_gb": 120.5
  }
}
```

**Response:**

```json
{
  "request_id": "a1b2c3d4-...",
  "predicted_class": 1,
  "predicted_label": "churn",
  "predicted_probability": 0.7234,
  "model_version": "1.0.0",
  "latency_ms": 12.45
}
```

### `POST /predict/batch`

Batch prediction (1–100 instances).

**Request:**

```json
{
  "instances": [
    { "tenure_months": 12, "...": "..." },
    { "tenure_months": 48, "...": "..." }
  ]
}
```

## Model

### `GET /model/info`

Returns model name, version, run ID, and feature columns.

### `GET /model/metrics`

Returns training metrics from the registered model metadata.

## Monitoring

### `GET /monitoring/prediction-summary`

Aggregated prediction statistics.

### `GET /monitoring/recent-predictions?limit=20`

Most recent logged predictions.

### `GET /monitoring/latency-summary`

Latency percentiles (avg, min, max, p50, p95).

## Example cURL

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "tenure_months": 24,
      "monthly_charges": 55.0,
      "total_charges": 1320.0,
      "contract_type": "One year",
      "payment_method": "Credit card",
      "internet_service": "DSL",
      "support_tickets": 1,
      "late_payments": 0,
      "usage_gb": 95.0
    }
  }'
```
