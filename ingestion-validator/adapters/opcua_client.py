import json
import random
from datetime import datetime

import requests

VALIDATOR_URL = (
    "http://localhost:8000/validate_batch?schema=sensor_timeseries.schema.json"
)


def build_record(value: float, machine_id: str = "DEVICE01") -> dict:
    """OPC-UA node’dan okunan değeri validator’ın beklediği JSON formatına çevirir."""
    return {
        "schema_ver": "dc/v1.0.0",
        "record_type": "sensor_timeseries",
        "site_id": "SITE01",
        "machine_id_mask": machine_id,
        "subsystem": "spindle",
        "sensor_type": "temp",
        "unit": "C",
        "fs_hz": 1000,
        "ts": datetime.utcnow().isoformat() + "Z",
        "seq": 1,
        "value": value,
    }


def send_to_validator(records):
    """JSON kayıt listesini validator servisine gönderir."""
    payload_file = "opcua_fake_batch.jsonl"
    with open(payload_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    with open(payload_file, "rb") as f:
        resp = requests.post(
            VALIDATOR_URL,
            files={"file": ("opcua_fake_batch.jsonl", f, "application/jsonl")},
        )
    print("Response:", resp.status_code, resp.text)


if __name__ == "__main__":
    # 🔧 Fake OPC-UA verileri üret
    fake_records = []
    for i in range(5):  # 5 sensör okuması örneği
        fake_value = round(random.uniform(25.0, 40.0), 2)
        record = build_record(fake_value, f"DEVICE{i+1:02d}")
        fake_records.append(record)

    print("📡 OPC-UA Fake Data:")
    for r in fake_records:
        print(r)

    send_to_validator(fake_records)
