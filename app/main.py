"""FastAPI application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import routes_health, routes_models, routes_monitoring, routes_predict
from app.config import settings
from app.core.database import init_db
from app.core.logging import logger
from app.core.model_loader import model_loader


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    try:
        model_loader.load()
        logger.info("Model loaded successfully")
    except FileNotFoundError:
        logger.warning("No model found in registry — train a model with: make train")
    yield


app = FastAPI(
    title="MLflow Model Deployment Pipeline",
    description="Zero-cost local MLOps inference API with prediction logging and monitoring",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(routes_health.router)
app.include_router(routes_predict.router)
app.include_router(routes_models.router)
app.include_router(routes_monitoring.router)


@app.get("/")
def root():
    return {
        "service": settings.app_name,
        "docs": "/docs",
        "health": "/health",
    }
