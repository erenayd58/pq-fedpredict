from fastapi import FastAPI, Body
from pydantic import BaseModel
from typing import List, Dict, Any
from app.utils import load_schema, write_rejects
from app.config import settings
from app.validator import split_valid_invalid
import uvicorn

app = FastAPI(title="ingestion-validator", version="1.0.0")

# 🔹 Global sayaç
stats = {"valid": 0, "invalid": 0}


class ValidateRequest(BaseModel):
    schema: str                 # e.g., "v1.0.0/sensor_reading.json"
    data: List[Dict[str, Any]]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/validate")
def validate(req: ValidateRequest = Body(...)):
    global stats
    schema_dict = load_schema(req.schema)

    # 🔹 veriyi doğrula
    valids, invalids = split_valid_invalid(req.data, schema_dict)
    valid_count = len(valids)
    invalid_count = len(invalids)

    # 🔹 sayaçları güncelle
    stats["valid"] += valid_count
    stats["invalid"] += invalid_count

    # 🔹 reject dosyası yaz
    rejects_file = write_rejects(invalids) if invalids else None

    return {
        "schema": req.schema,
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "rejects_file": rejects_file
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
        reload=False
    )
