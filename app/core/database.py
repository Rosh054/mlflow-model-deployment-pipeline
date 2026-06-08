"""SQLite database setup for prediction logging."""

import json
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    pass


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(String(64), unique=True, nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    input_features = Column(Text, nullable=False)
    predicted_class = Column(Integer, nullable=False)
    predicted_probability = Column(Float, nullable=False)
    model_version = Column(String(32), nullable=False)
    latency_ms = Column(Float, nullable=False)
    error = Column(Text, nullable=True)


engine = create_engine(settings.database_url, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    """Create database tables if they do not exist."""
    Base.metadata.create_all(bind=engine)


def get_db() -> Session:
    """Yield a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def log_prediction(
    db: Session,
    input_features: dict[str, Any],
    predicted_class: int,
    predicted_probability: float,
    model_version: str,
    latency_ms: float,
    request_id: str | None = None,
    error: str | None = None,
) -> PredictionLog:
    """Persist a prediction request to the database."""
    record = PredictionLog(
        request_id=request_id or str(uuid4()),
        timestamp=datetime.now(timezone.utc),
        input_features=json.dumps(input_features),
        predicted_class=predicted_class,
        predicted_probability=predicted_probability,
        model_version=model_version,
        latency_ms=latency_ms,
        error=error,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record
