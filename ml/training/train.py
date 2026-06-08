"""Training pipeline with MLflow experiment tracking."""

import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ml.data.generate_data import save_dataset
from ml.features.preprocessing import FEATURE_COLUMNS, build_preprocessor, extract_features
from ml.models.model_config import METRIC_NAMES, PRIMARY_METRIC, get_model_specs
from ml.training.evaluate import compute_metrics, save_evaluation_artifacts, select_best_run


def load_or_generate_data(data_path: str, n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Load existing dataset or generate a new one."""
    path = Path(data_path)
    if not path.exists():
        save_dataset(path, n_rows=n_rows, seed=seed)
    return pd.read_csv(path)


def train_all_models(
    data_path: str = "data/churn_dataset.csv",
    experiment_name: str = "customer-churn-classification",
    tracking_uri: str | None = None,
    artifact_dir: str = "data/artifacts",
    n_rows: int = 5000,
    seed: int = 42,
    test_size: float = 0.2,
) -> dict[str, Any]:
    """Train multiple models, log to MLflow, and return comparison results."""
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    df = load_or_generate_data(data_path, n_rows=n_rows, seed=seed)
    X = extract_features(df)
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)

    artifact_path = Path(artifact_dir)
    artifact_path.mkdir(parents=True, exist_ok=True)
    preprocessor_path = artifact_path / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)

    run_summaries: list[dict[str, Any]] = []

    for spec in get_model_specs():
        with mlflow.start_run(run_name=spec.name) as run:
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("classifier", spec.estimator),
                ]
            )
            pipeline.fit(X_train, y_train)

            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            metrics = compute_metrics(y_test.values, y_pred, y_proba)

            mlflow.log_param("model_type", spec.name)
            mlflow.log_param("random_seed", seed)
            mlflow.log_param("n_rows", n_rows)
            mlflow.log_param("test_size", test_size)
            for param_name, param_value in spec.params.items():
                mlflow.log_param(param_name, param_value)

            for metric_name in METRIC_NAMES:
                mlflow.log_metric(metric_name, metrics[metric_name])

            eval_dir = artifact_path / spec.name
            artifacts = save_evaluation_artifacts(
                y_test.values, y_pred, eval_dir, spec.name
            )
            for artifact_file in artifacts.values():
                mlflow.log_artifact(artifact_file, artifact_path="evaluation")

            model_path = artifact_path / f"{spec.name}_pipeline.joblib"
            joblib.dump(pipeline, model_path)
            mlflow.log_artifact(str(model_path), artifact_path="model")
            mlflow.sklearn.log_model(pipeline, artifact_path="sklearn-model")

            run_summaries.append(
                {
                    "run_id": run.info.run_id,
                    "model_name": spec.name,
                    "metrics": metrics,
                    "model_path": str(model_path),
                    "pipeline": pipeline,
                }
            )

    best = select_best_run(run_summaries, metric=PRIMARY_METRIC)
    return {
        "runs": run_summaries,
        "best": best,
        "preprocessor_path": str(preprocessor_path),
        "feature_columns": FEATURE_COLUMNS,
        "test_metrics": {r["model_name"]: r["metrics"] for r in run_summaries},
    }


def register_best_model(
    best_run: dict[str, Any],
    registry_dir: str = "models/registry",
    version: str = "1.0.0",
) -> Path:
    """Copy the best model and metadata to the local model registry."""
    registry = Path(registry_dir)
    version_dir = registry / f"v{version}"
    if version_dir.exists():
        shutil.rmtree(version_dir)
    version_dir.mkdir(parents=True)

    src_model = Path(best_run["model_path"])
    dest_model = version_dir / "model.joblib"
    shutil.copy2(src_model, dest_model)

    metadata = {
        "model_name": best_run["model_name"],
        "run_id": best_run["run_id"],
        "version": version,
        "metrics": best_run["metrics"],
        "primary_metric": PRIMARY_METRIC,
    }
    metadata_path = version_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))

    return version_dir
