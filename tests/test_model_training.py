"""Training pipeline and data generation tests."""

import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from ml.data.generate_data import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    generate_churn_dataset,
    save_dataset,
)
from ml.training.evaluate import compute_metrics, select_best_run
from ml.training.train import register_best_model, train_all_models

REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


def test_dataset_shape_and_columns():
    df = generate_churn_dataset(n_rows=5000, seed=42)
    assert len(df) == 5000
    for col in REQUIRED_COLUMNS:
        assert col in df.columns


def test_dataset_deterministic():
    df1 = generate_churn_dataset(n_rows=100, seed=42)
    df2 = generate_churn_dataset(n_rows=100, seed=42)
    pd.testing.assert_frame_equal(df1, df2)


def test_churn_label_binary():
    df = generate_churn_dataset(n_rows=1000, seed=42)
    assert set(df["churn"].unique()).issubset({0, 1})


def test_save_dataset_creates_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "churn.csv"
        save_dataset(path, n_rows=100, seed=42)
        assert path.exists()
        df = pd.read_csv(path)
        assert len(df) == 100


def test_compute_metrics():
    import numpy as np

    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 1])
    y_proba = np.array([0.1, 0.9, 0.4, 0.2, 0.8])
    metrics = compute_metrics(y_true, y_pred, y_proba)
    assert "accuracy" in metrics
    assert "f1" in metrics
    assert "roc_auc" in metrics
    assert 0 <= metrics["accuracy"] <= 1


def test_select_best_run():
    runs = [
        {"model_name": "a", "metrics": {"f1": 0.7}},
        {"model_name": "b", "metrics": {"f1": 0.85}},
        {"model_name": "c", "metrics": {"f1": 0.75}},
    ]
    best = select_best_run(runs, metric="f1")
    assert best["model_name"] == "b"


@pytest.mark.slow
def test_training_pipeline_produces_metrics():
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = os.path.join(tmpdir, "churn.csv")
        artifact_dir = os.path.join(tmpdir, "artifacts")
        registry_dir = os.path.join(tmpdir, "registry")

        results = train_all_models(
            data_path=data_path,
            experiment_name="test-experiment",
            tracking_uri=None,
            artifact_dir=artifact_dir,
            n_rows=500,
            seed=42,
        )

        assert len(results["runs"]) == 3
        assert "best" in results
        for run in results["runs"]:
            assert "metrics" in run
            for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
                assert metric in run["metrics"]

        registry_path = register_best_model(
            results["best"],
            registry_dir=registry_dir,
            version="1.0.0",
        )
        assert (registry_path / "model.joblib").exists()
        assert (registry_path / "metadata.json").exists()
