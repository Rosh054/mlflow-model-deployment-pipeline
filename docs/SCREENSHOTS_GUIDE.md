# Screenshots Guide

Capture these screenshots for your portfolio, README, and LinkedIn posts.

## 1. MLflow Experiment List

**How:** Run `make mlflow`, then `make train`. Open http://localhost:5000

**Capture:** The experiment list showing `customer-churn-classification` with 3 runs.

**Filename suggestion:** `mlflow-experiments.png`

## 2. MLflow Run Metrics

**How:** Click into the experiment → select a run

**Capture:** Metrics tab showing accuracy, precision, recall, F1, ROC-AUC.

**Filename suggestion:** `mlflow-metrics.png`

## 3. MLflow Artifacts

**How:** Same run → Artifacts tab

**Capture:** Confusion matrix PNG and classification report JSON.

**Filename suggestion:** `mlflow-artifacts.png`

## 4. FastAPI Swagger Docs

**How:** Run `make api` → open http://localhost:8000/docs

**Capture:** Full API documentation page with all endpoint groups.

**Filename suggestion:** `fastapi-swagger.png`

## 5. Prediction API Response

**How:** Use Swagger "Try it out" on `POST /predict` or run:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"features": {...}}'
```

**Capture:** Request payload and JSON response with predicted class and probability.

**Filename suggestion:** `prediction-response.png`

## 6. Monitoring Summary

**How:** Run `make demo` or `python scripts/seed_demo_predictions.py`, then:

```bash
curl http://localhost:8000/monitoring/prediction-summary
```

**Capture:** JSON showing total predictions, latency, class distribution.

**Filename suggestion:** `monitoring-summary.png`

## 7. Test Results

**How:** Run `make test`

**Capture:** Terminal output showing all tests passing.

**Filename suggestion:** `pytest-results.png`

## 8. Docker Containers

**How:** Run `make up` then `docker compose ps`

**Capture:** Both `mlflow` and `api` containers running and healthy.

**Filename suggestion:** `docker-containers.png`

## Tips

- Use a clean terminal theme with readable font size
- Crop screenshots to relevant content
- Store in `docs/screenshots/` (add to `.gitignore` if large)
- Reference screenshots in your README with relative paths
