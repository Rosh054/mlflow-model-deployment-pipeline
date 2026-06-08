"""Pytest fixtures."""

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("SQLITE_DB_PATH", "data/test_prediction_logs.db")

from app.core.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client(db_session, tmp_path, monkeypatch):
    """Test client with in-memory DB and optional model."""
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db

    registry_dir = tmp_path / "registry" / "v1.0.0"
    registry_dir.mkdir(parents=True)

    model_exists = (ROOT / "models" / "registry" / "v1.0.0" / "model.joblib").exists()
    if model_exists:
        import shutil

        shutil.copy2(
            ROOT / "models" / "registry" / "v1.0.0" / "model.joblib",
            registry_dir / "model.joblib",
        )
        metadata_src = ROOT / "models" / "registry" / "v1.0.0" / "metadata.json"
        if metadata_src.exists():
            shutil.copy2(metadata_src, registry_dir / "metadata.json")

    monkeypatch.setenv("MODEL_REGISTRY_DIR", str(tmp_path / "registry"))
    monkeypatch.setenv("MODEL_VERSION", "1.0.0")

    from app.config import settings
    from app.core import model_loader as ml_module

    ml_module.model_loader = ml_module.ModelLoader()
    monkeypatch.setattr(settings, "model_registry_dir", str(tmp_path / "registry"))

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
def sample_features():
    return {
        "tenure_months": 24,
        "monthly_charges": 55.0,
        "total_charges": 1320.0,
        "contract_type": "One year",
        "payment_method": "Credit card",
        "internet_service": "DSL",
        "support_tickets": 1,
        "late_payments": 0,
        "usage_gb": 95.0,
    }
