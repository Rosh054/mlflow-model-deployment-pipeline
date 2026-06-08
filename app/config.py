"""Application configuration."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "mlflow-model-deployment-pipeline"
    app_env: str = "development"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    data_dir: str = "data"
    model_registry_dir: str = "models/registry"
    sqlite_db_path: str = "data/prediction_logs.db"

    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "customer-churn-classification"
    mlflow_artifact_root: str = "./mlruns"

    model_version: str = "1.0.0"
    random_seed: int = 42

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parent.parent

    @property
    def model_path(self) -> Path:
        registry = self.project_root / self.model_registry_dir
        return registry / f"v{self.model_version}" / "model.joblib"

    @property
    def metadata_path(self) -> Path:
        return (
            self.project_root / self.model_registry_dir / f"v{self.model_version}" / "metadata.json"
        )

    @property
    def database_url(self) -> str:
        db_path = self.project_root / self.sqlite_db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path}"


settings = Settings()
