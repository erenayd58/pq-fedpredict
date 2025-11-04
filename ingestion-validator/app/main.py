from fastapi import FastAPI, Body, UploadFile, File
from pydantic import BaseModel
from typing import List, Dict, Any
from app.utils import load_schema, write_rejects
from app.config import settings
from app.validator import split_valid_invalid
import pandas as pd
import json
import os
from datetime import datetime
import uvicorn

app = FastAPI(title="ingestion-validator", version="2.0.0")

# 🔹 Global sayaç
stats = {"valid": 0, "invalid": 0}


class ValidateRequest(BaseModel):
    schema: str                 # e.g., "v1.0.0/sensor_reading.json"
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

    return {
        "schema": req.schema,
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "rejects_file": rejects_file
    }


# ============================================================
# 🔸 2️⃣ Toplu Doğrulama (Sprint-2)
# ============================================================
@app.post("/validate_batch")
async def validate_batch(schema: str, file: UploadFile = File(...)):
    """
    JSONL veya Parquet dosyasındaki kayıtları toplu doğrular.
    Örnek kullanım:
        curl -X POST -F "schema=v1.0.0/sensor_reading.json" -F "file=@data.jsonl" http://localhost:8000/validate_batch
    """
    global stats

    # 🔹 rejects klasörü
    os.makedirs("rejects", exist_ok=True)

    # 🔹 Dosya okuma
    if file.filename.endswith(".jsonl"):
        content = (await file.read()).decode().splitlines()
        records = [json.loads(line) for line in content]
    elif file.filename.endswith(".parquet"):
        df = pd.read_parquet(file.file)
        records = df.to_dict(orient="records")
    else:
        return {"error": "Unsupported file format. Please use .jsonl or .parquet"}

    # 🔹 Schema yükle
    schema_dict = load_schema(schema)

    # 🔹 Doğrulama
    valids, invalids = split_valid_invalid(records, schema_dict)
    valid_count = len(valids)
    invalid_count = len(invalids)

    stats["valid"] += valid_count
    stats["invalid"] += invalid_count

    # 🔹 Reject detaylarını yaz
    rejects_file = None
    if invalids:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        rejects_file = f"rejects/rejects_{ts}.jsonl"
        with open(rejects_file, "w", encoding="utf-8") as f:
            for rec in invalids:
                f.write(json.dumps({
                    "code": "SCHEMA_VALIDATION_ERROR",
                    "field": rec.get("field"),
                    "reason": rec.get("reason", "Schema mismatch"),
                    "sample": rec
                }, ensure_ascii=False) + "\n")

    return {
        "schema": schema,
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
