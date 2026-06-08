"""Load the registered model from the local registry."""

import json
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from app.config import settings
from app.core.logging import logger


class ModelLoader:
    """Singleton-style loader for the production model."""

    def __init__(self) -> None:
        self._pipeline: Pipeline | None = None
        self._metadata: dict[str, Any] | None = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._pipeline is not None

    def load(self) -> None:
        """Load model pipeline and metadata from disk."""
        model_path = settings.model_path
        metadata_path = settings.metadata_path

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run training first: make train"
            )

        self._pipeline = joblib.load(model_path)
        if metadata_path.exists():
            self._metadata = json.loads(metadata_path.read_text())
        else:
            self._metadata = {"version": settings.model_version, "metrics": {}}

        self._loaded = True
        logger.info("Loaded model from %s", model_path)

    @property
    def pipeline(self) -> Pipeline:
        if not self.is_loaded:
            self.load()
        assert self._pipeline is not None
        return self._pipeline

    @property
    def metadata(self) -> dict[str, Any]:
        if not self.is_loaded:
            self.load()
        return self._metadata or {}

    def predict(self, features: dict[str, Any]) -> tuple[int, float]:
        """Run inference on a single feature dict."""
        import pandas as pd

        df = pd.DataFrame([features])
        pipeline = self.pipeline
        pred_class = int(pipeline.predict(df)[0])
        proba = float(pipeline.predict_proba(df)[0][1])
        return pred_class, proba

    def predict_batch(self, features_list: list[dict[str, Any]]) -> list[tuple[int, float]]:
        """Run inference on a batch of feature dicts."""
        import pandas as pd

        df = pd.DataFrame(features_list)
        pipeline = self.pipeline
        preds = pipeline.predict(df)
        probas = pipeline.predict_proba(df)[:, 1]
        return [(int(p), float(prob)) for p, prob in zip(preds, probas)]


model_loader = ModelLoader()
