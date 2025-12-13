import logging
import os
import random
import time
from datetime import datetime
from typing import Any, Dict

import requests

try:
    import serial
except ImportError:
    serial = None

logger = logging.getLogger("rs485_bridge")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)

VALIDATOR_URL = os.getenv("VALIDATOR_URL", "http://ingestion-validator:8000/validate")
SCHEMA_NAME = "dc/v1.0.0"
RS485_PORT = os.getenv("RS485_PORT", "/dev/ttyUSB0")
RS485_BAUD = int(os.getenv("RS485_BAUD", "115200"))
POLL_DELAY_SEC = float(os.getenv("POLL_DELAY_SEC", "0.1"))


def parse_raw_line(raw_line: str) -> Dict[str, Any]:
    """
    Ham RS485 satırını alır ve *gerçek Data Contract* formatına dönüştürür.
    Tarık gerçek formatı verdiğinde bu fonksiyon güncellenecek.
    """
    parts = raw_line.strip().split(";")

    # Dummy parse – Tarık’ın formatı gelene kadar
    _ = parts[0]  # raw timestamp – ileride gerçek ts alanına bağlanabilir
    machine_id_mask = parts[1]
    raw_value = float(parts[3]) if len(parts) > 3 else 0.0

    # DC/v1.0.0 uyumlu sample üret
    dc_sample = {
        "schema_ver": "dc/v1.0.0",
        "record_type": "sensor_timeseries",
        "site_id": "YTU01",
        "machine_id_mask": machine_id_mask,
        "subsystem": "axisX",
        "sensor_type": "temp",
        "unit": "°C",
        "fs_hz": 1,
        "ts": datetime.utcnow().isoformat() + "Z",
        "seq": random.randint(1, 999999),
        "value": raw_value,
    }

    return dc_sample


def build_payload(sample: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema": "v1.0.0/sensor_timeseries.schema.json",
        "data": [sample],
    }


def send_to_validator(payload: Dict[str, Any]) -> Dict[str, Any]:
    resp = requests.post(VALIDATOR_URL, json=payload, timeout=5)
    resp.raise_for_status()
    return resp.json()


def main():
    logger.info("RS-485 bridge starting...")
    logger.info("Validator URL: %s", VALIDATOR_URL)

    ser = None  # Gerçek RS485 daha sonra

    while True:
        try:
            if ser is None:
                raw = "2025-11-25T11:00:00;MACHINE01;123;35.7"
                time.sleep(POLL_DELAY_SEC)
            else:
                raw = ser.readline().decode(errors="ignore")
                if not raw.strip():
                    time.sleep(POLL_DELAY_SEC)
                    continue

            sample = parse_raw_line(raw)
            payload = build_payload(sample)

            result = send_to_validator(payload)
            logger.info("Validator response: %s", result)

        except Exception as e:
            logger.error("Hata: %s", e)
            time.sleep(0.3)


if __name__ == "__main__":
    main()
