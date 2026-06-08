"""Monitoring endpoint tests."""

import json

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from app.core.database import Base, PredictionLog, get_db
from app.main import app
from ml.data.generate_data import generate_churn_dataset
from ml.features.preprocessing import build_preprocessor, extract_features


@pytest.fixture
def monitoring_client(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.config import settings
    from app.core import model_loader as ml_module

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine)
    Base.metadata.create_all(bind=engine)

    df = generate_churn_dataset(n_rows=100, seed=42)
    X = extract_features(df)
    y = df["churn"]
    preprocessor = build_preprocessor()
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=10, random_state=42)),
        ]
    )
    pipeline.fit(X, y)

    registry_dir = tmp_path / "registry" / "v1.0.0"
    registry_dir.mkdir(parents=True)
    joblib.dump(pipeline, registry_dir / "model.joblib")
    metadata = {"model_name": "rf", "version": "1.0.0", "metrics": {}}
    (registry_dir / "metadata.json").write_text(json.dumps(metadata))

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(settings, "model_registry_dir", str(tmp_path / "registry"))
    ml_module.model_loader = ml_module.ModelLoader()

    db = TestingSessionLocal()
    for i in range(5):
        db.add(
            PredictionLog(
                request_id=f"req-{i}",
                input_features="{}",
                predicted_class=i % 2,
                predicted_probability=0.5 + i * 0.05,
                model_version="1.0.0",
                latency_ms=10.0 + i,
            )
        )
    db.commit()
    db.close()

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


def test_prediction_summary(monitoring_client):
    response = monitoring_client.get("/monitoring/prediction-summary")
    assert response.status_code == 200
    data = response.json()
    assert data["total_predictions"] == 5
    assert "average_latency_ms" in data
    assert "class_distribution" in data


def test_recent_predictions(monitoring_client):
    response = monitoring_client.get("/monitoring/recent-predictions?limit=3")
    assert response.status_code == 200
    data = response.json()
    assert data["count"] <= 3
    assert len(data["predictions"]) <= 3


def test_latency_summary(monitoring_client):
    response = monitoring_client.get("/monitoring/latency-summary")
    assert response.status_code == 200
    data = response.json()
    assert data["sample_count"] == 5
    assert data["p50_ms"] > 0
