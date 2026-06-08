# Architecture

## System Overview

```mermaid
flowchart LR
    A[Synthetic Churn Data] --> B[Training Pipeline]
    B --> C[MLflow Tracking]
    B --> D[Model Evaluation]
    D --> E[Best Model Registry]
    E --> F[FastAPI Serving]
    F --> G[SQLite Prediction Logs]
    G --> H[Monitoring APIs]
    C --> I[MLflow UI]
```

## Components

### 1. Synthetic Data Generation

`ml/data/generate_data.py` creates a deterministic 5,000-row customer churn dataset with business-relevant features (tenure, charges, contract type, etc.). The seed ensures reproducibility across runs and CI.

### 2. Training Pipeline

`ml/training/train.py` orchestrates:

- Train/test split (80/20, stratified)
- Preprocessing (scaling + one-hot encoding)
- Training of 3 classifiers: Logistic Regression, Random Forest, HistGradientBoosting
- Metric computation: accuracy, precision, recall, F1, ROC-AUC
- MLflow logging of parameters, metrics, and artifacts
- Best model selection by F1 score

### 3. MLflow Experiment Tracking

Runs locally with a file-based backend (`./mlruns`). Each model type gets its own run with:

- Hyperparameters
- Evaluation metrics
- Confusion matrix PNG
- Classification report JSON
- Serialized sklearn pipeline

### 4. Local Model Registry

The best model is copied to `models/registry/v{version}/` with:

- `model.joblib` — full sklearn pipeline
- `metadata.json` — run ID, metrics, model name

### 5. FastAPI Inference Service

Serves predictions via REST:

| Endpoint | Purpose |
|----------|---------|
| `GET /health` | Liveness check |
| `GET /ready` | Readiness (model loaded) |
| `POST /predict` | Single prediction |
| `POST /predict/batch` | Batch prediction |
| `GET /model/info` | Model metadata |
| `GET /model/metrics` | Training metrics |
| `GET /monitoring/*` | Inference analytics |

### 6. Prediction Logging

Every inference request is logged to SQLite with:

- Request ID, timestamp, input features
- Predicted class and probability
- Model version, latency (ms)

### 7. Monitoring Simulation

Monitoring endpoints aggregate logged predictions to simulate production observability:

- Total prediction count and error count
- Average latency and churn probability
- Class distribution
- Recent requests and latency percentiles

## Design Principles

- **Zero-cost**: No cloud accounts, GPUs, or paid APIs required
- **Local-first**: MLflow file store, SQLite logs, Docker Compose optional
- **Reproducible**: Fixed random seeds, versioned model registry
- **Portfolio-ready**: Demonstrates end-to-end MLOps without over-engineering
