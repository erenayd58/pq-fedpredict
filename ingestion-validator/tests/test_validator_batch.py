import json
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from app.main import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app)


def test_validate_batch_success(tmp_path):
    # 🧩 Geçerli örnek veri
    valid_data = {
        "schema_ver": "dc/v1.0.0",
        "record_type": "sensor_timeseries",
        "site_id": "SITE01",
        "machine_id_mask": "MACHINE123",
        "subsystem": "spindle",
        "sensor_type": "temp",
        "unit": "C",
        "fs_hz": 1000,
        "ts": "2025-10-29T19:00:00Z",
        "seq": 1,
        "value": 35.2,
    }

    # ❌ Geçersiz örnek (örneğin 'value' eksik)
    invalid_data = valid_data.copy()
    invalid_data.pop("value")

    # 🧾 JSONL formatında iki satır: biri valid, biri invalid
    sample_file = tmp_path / "sample.jsonl"
    with open(sample_file, "w", encoding="utf-8") as f:
        f.write(json.dumps(valid_data) + "\n")
        f.write(json.dumps(invalid_data) + "\n")

    # 🚀 İstek gönder
    with open(sample_file, "rb") as f:
        response = client.post(
            "/validate_batch?schema=sensor_timeseries.schema.json",
            files={"file": ("sample.jsonl", f, "application/jsonl")},
        )

    # 🧠 Yanıtı doğrula
    assert response.status_code == 200
    data = response.json()
    assert data["valid_count"] == 1
    assert data["invalid_count"] == 1
    assert data["schema"] == "sensor_timeseries.schema.json"
