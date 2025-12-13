import os
from pathlib import Path

from dotenv import load_dotenv

env_path = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=env_path, override=True)


class Settings:
    SERVICE_NAME = os.getenv("SERVICE_NAME", "ingestion-validator")
    ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", 8000))
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    SCHEMA_PATH = os.getenv("SCHEMA_PATH", "/app/app/schemas/v1.0.0/")
    REJECT_PATH = os.getenv("REJECT_PATH", "/app/app/rejects/")
    # MLflow tracking URI shared with drift logger so experiments go to central server
    MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    # Toggle dedicated drift MLflow logging without affecting other ML components
    DRIFT_MLFLOW_ENABLED = (
        os.getenv("DRIFT_MLFLOW_ENABLED", "true").lower() == "true"
    )

    # Drift monitoring settings
    DRIFT_ENABLED = os.getenv("DRIFT_ENABLED", "true").lower() == "true"
    METRICS_API_URL = os.getenv("METRICS_API_URL", "http://metrics-api:8000")
    DRIFT_PSI_THRESHOLD = float(os.getenv("DRIFT_PSI_THRESHOLD", "0.25"))
    DRIFT_KL_THRESHOLD = float(os.getenv("DRIFT_KL_THRESHOLD", "0.5"))
    DRIFT_BASELINE_DATA_PATH = os.getenv("DRIFT_BASELINE_DATA_PATH", None)
    DRIFT_MIN_BASELINE_SAMPLES = int(os.getenv("DRIFT_MIN_BASELINE_SAMPLES", "100"))


settings = Settings()
