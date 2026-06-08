"""Prediction API tests."""

import json
from pathlib import Path

import joblib
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def trained_model_registry(tmp_path):
    """Create a minimal trained model for API tests."""
    from ml.data.generate_data import generate_churn_dataset
    from ml.features.preprocessing import build_preprocessor, extract_features

    df = generate_churn_dataset(n_rows=200, seed=42)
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
    (registry_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_name": "random_forest",
                "version": "1.0.0",
                "run_id": "test-run",
                "metrics": {"f1": 0.8, "accuracy": 0.85},
                "primary_metric": "f1",
            }
        )
    )
    return tmp_path


def test_predict_endpoint(trained_model_registry, sample_features, monkeypatch):
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.core import model_loader as ml_module
    from app.core.database import Base, get_db
    from app.main import app

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setenv("MODEL_REGISTRY_DIR", str(trained_model_registry / "registry"))
    ml_module.model_loader = ml_module.ModelLoader()

    from app.config import settings
    registry = str(trained_model_registry / "registry")
    monkeypatch.setattr(settings, "model_registry_dir", registry)

    client = TestClient(app)
    response = client.post("/predict", json={"features": sample_features})
    assert response.status_code == 200
    data = response.json()
    assert "predicted_class" in data
    assert data["predicted_class"] in [0, 1]
    assert "predicted_probability" in data
    assert "request_id" in data
    app.dependency_overrides.clear()


def test_predict_batch_endpoint(trained_model_registry, sample_features, monkeypatch):
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.core import model_loader as ml_module
    from app.core.database import Base, get_db
    from app.main import app

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setenv("MODEL_REGISTRY_DIR", str(trained_model_registry / "registry"))
    ml_module.model_loader = ml_module.ModelLoader()

    from app.config import settings
    registry = str(trained_model_registry / "registry")
    monkeypatch.setattr(settings, "model_registry_dir", registry)

    client = TestClient(app)
    response = client.post(
        "/predict/batch",
        json={"instances": [sample_features, sample_features]},
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["predictions"]) == 2
    app.dependency_overrides.clear()
