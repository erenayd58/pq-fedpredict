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
    MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

settings = Settings()
