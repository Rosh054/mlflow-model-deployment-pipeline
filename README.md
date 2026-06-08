# MLflow Model Deployment & Monitoring Pipeline

A **zero-cost, local-only MLOps portfolio project** that trains customer churn classifiers, tracks experiments with MLflow, registers the best model, serves predictions through FastAPI, logs inference requests to SQLite, and exposes monitoring-style analytics.

> **Honest note:** This runs entirely on your machine. No AWS, no GPUs, no paid APIs, no credit card required.

## Why This Project Matters

Hiring managers for ML/MLOps roles want to see the full lifecycle — not just a Jupyter notebook. This project demonstrates:

- Experiment tracking and model comparison
- Reproducible training with artifact management
- Production-style API serving with schema validation
- Prediction logging and monitoring simulation
- Tests and CI checks

## Architecture

```mermaid
flowchart LR
    A[Synthetic Churn Data] --> B[Training Pipeline]
    B --> C[MLflow Tracking]
    B --> D[Model Evaluation]
    D --> E[Best Model Registry]
    E --> F[FastAPI Serving]
    F --> G[SQLite Prediction Logs]
    G --> H[Monitoring APIs]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for details.

## Tech Stack

| Layer | Technology |
|-------|------------|
| ML | scikit-learn, pandas, numpy |
| Tracking | MLflow (local file store) |
| API | FastAPI, Pydantic, Uvicorn |
| Logging DB | SQLite |
| Containers | Docker Compose |
| Tests | pytest |
| CI | GitHub Actions |

## Quick Start

### Prerequisites

- Python 3.11+
- (Optional) Docker & Docker Compose

### 1. Install

```bash
cd mlflow-model-deployment-pipeline
make install
source .venv/bin/activate
cp .env.example .env
```

### 2. Train Models

```bash
make train
```

This will:
- Generate a 5,000-row synthetic churn dataset
- Train 3 models (Logistic Regression, Random Forest, HistGradientBoosting)
- Log experiments to MLflow
- Register the best model (by F1) to `models/registry/v1.0.0/`

### 3. View MLflow UI

```bash
make mlflow
# Open http://localhost:5000
```

### 4. Start API

```bash
make api
# Open http://localhost:8000/docs
```

### 5. Make a Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

### 6. Seed Demo Predictions & Check Monitoring

```bash
# In another terminal (with API running)
python scripts/seed_demo_predictions.py

curl http://localhost:8000/monitoring/prediction-summary
```

### 7. Run Tests

```bash
make test
```

## Docker Compose

```bash
make up      # Start MLflow + API
make down    # Stop services
```

Train locally first so the model exists in `models/registry/` before starting the API container.

## Project Structure

```
mlflow-model-deployment-pipeline/
├── app/                    # FastAPI application
│   ├── api/                # Route handlers
│   ├── core/               # Model loader, database, logging
│   ├── schemas/            # Pydantic models
│   └── services/           # Business logic
├── ml/                     # ML pipeline
│   ├── data/               # Dataset generation
│   ├── features/           # Preprocessing
│   ├── training/           # Train, evaluate, register
│   └── models/             # Model config
├── scripts/                # CLI utilities
├── tests/                  # pytest suite
├── docs/                   # Architecture, API, model card
├── models/registry/        # Local model registry
└── .github/workflows/      # CI pipeline
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness check |
| GET | `/ready` | Readiness (model loaded) |
| POST | `/predict` | Single prediction |
| POST | `/predict/batch` | Batch prediction |
| GET | `/model/info` | Model metadata |
| GET | `/model/metrics` | Training metrics |
| GET | `/monitoring/prediction-summary` | Aggregated stats |
| GET | `/monitoring/recent-predictions` | Recent requests |
| GET | `/monitoring/latency-summary` | Latency percentiles |

Full reference: [docs/API.md](docs/API.md)

## Makefile Commands

| Command | Description |
|---------|-------------|
| `make install` | Create venv and install dependencies |
| `make train` | Train all models and register best |
| `make mlflow` | Start MLflow tracking server |
| `make api` | Start FastAPI server |
| `make up` | Docker Compose up |
| `make down` | Docker Compose down |
| `make test` | Run pytest |
| `make demo` | Train + seed demo predictions |
| `make clean` | Remove artifacts and venv |

## Resume Positioning

**Title:** MLflow Model Deployment & Monitoring Pipeline

**Subtitle:** MLflow, FastAPI, scikit-learn, Docker, SQLite

See [docs/RESUME_BULLETS.md](docs/RESUME_BULLETS.md) for role-specific bullets.

## Screenshots Checklist

- [ ] MLflow experiment list
- [ ] MLflow run metrics
- [ ] Best model artifact
- [ ] FastAPI Swagger docs
- [ ] Prediction API response
- [ ] Monitoring summary
- [ ] Test results
- [ ] Docker containers running

Guide: [docs/SCREENSHOTS_GUIDE.md](docs/SCREENSHOTS_GUIDE.md)

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [MLflow Workflow](docs/MLFLOW_WORKFLOW.md)
- [API Reference](docs/API.md)
- [Model Card](docs/MODEL_CARD.md)

## License

MIT — use freely for learning and portfolio purposes.
