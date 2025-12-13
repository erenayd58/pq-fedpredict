import json
import logging
from typing import Any, Dict, List

import pandas as pd
import uvicorn
from app.config import settings
from app.drift_manager import get_drift_manager, initialize_drift_manager
from app.utils import load_schema, write_rejects
from app.validator import split_valid_invalid
from fastapi import Body, FastAPI, File, UploadFile
from pydantic import BaseModel

logger = logging.getLogger(__name__)

app = FastAPI(title="ingestion-validator", version="2.0.0")

# 🔹 Global sayaç
stats = {"valid": 0, "invalid": 0}

# 🔹 Initialize drift manager
drift_manager = initialize_drift_manager(
    enabled=settings.DRIFT_ENABLED,
    metrics_api_url=settings.METRICS_API_URL,
    psi_threshold=settings.DRIFT_PSI_THRESHOLD,
    kl_threshold=settings.DRIFT_KL_THRESHOLD,
    baseline_data_path=settings.DRIFT_BASELINE_DATA_PATH,
    min_baseline_samples=settings.DRIFT_MIN_BASELINE_SAMPLES,
    mlflow_enabled=settings.DRIFT_MLFLOW_ENABLED,
    mlflow_tracking_uri=settings.MLFLOW_TRACKING_URI,
)


class ValidateRequest(BaseModel):
    schema: str  # e.g., "v1.0.0/sensor_reading.json"
    data: List[Dict[str, Any]]


@app.get("/health")
def health():
    return {"status": "ok"}


# ============================================================
# 🔸 1️⃣ Tekli Doğrulama (Sprint-1)
# ============================================================
@app.post("/validate")
def validate(req: ValidateRequest = Body(...)):
    global stats
    schema_dict = load_schema(req.schema)

    # veriyi doğrula
    valids, invalids = split_valid_invalid(req.data, schema_dict)
    valid_count = len(valids)
    invalid_count = len(invalids)

    # sayaçları güncelle
    stats["valid"] += valid_count
    stats["invalid"] += invalid_count

    # reject dosyası yaz
    rejects_file = write_rejects(invalids) if invalids else None

    # 🔹 Drift monitoring: valid veriler üzerinde drift kontrolü yap
    if valids and drift_manager:
        try:
            drift_manager.process_valid_records(valids)
        except Exception as e:
            # Drift monitoring hatası validation'ı etkilememeli
            logger.error(f"Drift monitoring error: {e}")

    return {
        "schema": req.schema,
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "rejects_file": rejects_file,
    }


# ============================================================
# 🔸 2️⃣ Toplu Doğrulama (Sprint-2)
# ============================================================
@app.post("/validate_batch")
async def validate_batch(schema: str, file: UploadFile = File(...)):
    """
    JSONL veya Parquet dosyasındaki kayıtları toplu doğrular.

    Örnek kullanım:
        curl -X POST \\
          -F "schema=v1.0.0/sensor_reading.json" \\
          -F "file=@data.jsonl" \\
          http://localhost:8000/validate_batch
    """
    global stats

    # 🔹 Dosya okuma
    if file.filename.endswith(".jsonl"):
        content = (await file.read()).decode().splitlines()
        records = [json.loads(line) for line in content]
    elif file.filename.endswith(".parquet"):
        df = pd.read_parquet(file.file)
        records = df.to_dict(orient="records")
    else:
        return {
            "error": "Unsupported file format. Please use .jsonl or .parquet",
        }

    # 🔹 Schema yükle
    schema_dict = load_schema(schema)

    # 🔹 Doğrulama
    valids, invalids = split_valid_invalid(records, schema_dict)
    valid_count = len(valids)
    invalid_count = len(invalids)

    stats["valid"] += valid_count
    stats["invalid"] += invalid_count

    # 🔹 Reject detaylarını yaz
    rejects_file = (
        write_rejects(invalids, default_filename=file.filename) if invalids else None
    )

    # 🔹 Drift monitoring: valid veriler üzerinde drift kontrolü yap
    if valids and drift_manager:
        try:
            drift_manager.process_valid_records(valids)
        except Exception as e:
            # Drift monitoring hatası validation'ı etkilememeli
            logger.error(f"Drift monitoring error: {e}")

    return {
        "schema": schema,
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "rejects_file": rejects_file,
    }


@app.get("/stats")
def get_stats():
    return stats


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        log_level=settings.LOG_LEVEL.lower(),
        reload=False,
    )
