# MLflow Workflow

## Experiment Tracking Flow

```mermaid
sequenceDiagram
    participant Script as run_training.py
    participant MLflow as MLflow Server
    participant FS as File Store (mlruns/)
    participant Registry as models/registry/

    Script->>MLflow: set_experiment("customer-churn-classification")
    loop For each model (LR, RF, HGB)
        Script->>MLflow: start_run()
        Script->>MLflow: log_params()
        Script->>MLflow: log_metrics()
        Script->>MLflow: log_artifacts()
        Script->>MLflow: log_model()
        Script->>MLflow: end_run()
    end
    Script->>Script: select_best_run(by F1)
    Script->>Registry: copy best model + metadata
```

## Starting MLflow

```bash
# Option 1: Makefile
make mlflow

# Option 2: Docker Compose
docker compose up mlflow -d

# Option 3: Direct command
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri ./mlruns
```

Open the UI at **http://localhost:5000**

## What Gets Logged

| Category | Examples |
|----------|----------|
| Parameters | `model_type`, `n_estimators`, `random_seed`, `test_size` |
| Metrics | `accuracy`, `precision`, `recall`, `f1`, `roc_auc` |
| Artifacts | Confusion matrix PNG, classification report JSON |
| Model | Full sklearn pipeline via `mlflow.sklearn.log_model` |

## Comparing Runs

1. Open MLflow UI → Experiments → `customer-churn-classification`
2. Select all 3 runs → Compare
3. Sort by F1 or ROC-AUC to identify the best model
4. The training script automatically registers the best model locally

## Environment Variables

```bash
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=customer-churn-classification
MLFLOW_ARTIFACT_ROOT=./mlruns
```

When `MLFLOW_TRACKING_URI` is not set, MLflow uses the local `./mlruns` directory directly.
