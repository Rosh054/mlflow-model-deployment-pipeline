"""Health and readiness endpoints."""

from fastapi import APIRouter

from app.config import settings
from app.core.model_loader import model_loader
from app.schemas.response_schema import HealthResponse, ReadyResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        service=settings.app_name,
        environment=settings.app_env,
    )


@router.get("/ready", response_model=ReadyResponse)
def ready() -> ReadyResponse:
    loaded = False
    version = None
    try:
        model_loader.load()
        loaded = model_loader.is_loaded
        version = settings.model_version
        status = "ready" if loaded else "not_ready"
    except FileNotFoundError:
        status = "not_ready"

    return ReadyResponse(status=status, model_loaded=loaded, model_version=version)
