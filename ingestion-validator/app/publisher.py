import datetime
import random
import time

import requests

# Docker compose içindeki servis adı `ingestion-validator`
URL = "http://ingestion-validator:8000/validate"

# --- Parametreler ---
VALID_RATIO = 0.9  # %90 valid, %10 invalid örnek
NOISE_LEVEL = 0.05  # ±%5 ölçüm hatası
TIMESTAMP_JITTER = 0.3  # ±0.3 saniye timestamp jitter
MISSING_PROB = 0.05  # %5 olasılıkla eksik örnek
SEND_INTERVAL = 2  # 2 saniyede bir gönderim


def jitter_timestamp():
    """timestamp jitter uygula (±0.3s)"""
    now = datetime.datetime.utcnow()
    jitter = random.uniform(-TIMESTAMP_JITTER, TIMESTAMP_JITTER)
    return (now + datetime.timedelta(seconds=jitter)).isoformat() + "Z"


def noisy_value(true_val):
    """ölçüme ±%5 noise uygula"""
    noise = random.uniform(-NOISE_LEVEL, NOISE_LEVEL)
    return round(true_val * (1 + noise), 3)


def generate_valid_sample():
    """Data Contract'a birebir uyan örnek üret"""
    sensors = [
        ("accel", "m/s2", 3.1, "spindle", 12800),
        ("temp", "degC", 34.0, "axisX", 1),
        ("current", "A", 15.0, "hydraulic", 10),
        ("acoustic", "dB", 72.0, "coolant", 5),
    ]
    sensor_type, unit, baseline, subsystem, fs_hz = random.choice(sensors)
    value = noisy_value(baseline)
    return {
        "schema_ver": "dc/v1.0.0",
        "record_type": "sensor_timeseries",
        "site_id": "YTU01",
        "machine_id_mask": "CNC001",
        "subsystem": subsystem,  # Fix: align payload with schema's subsystem enum
        "sensor_type": sensor_type,
        "unit": unit,
        "fs_hz": fs_hz,  # Fix: ensure sampling rate field matches contract requirement
        "value": value,
        "ts": jitter_timestamp(),
        "seq": random.randint(0, 10000),
    }


def generate_invalid_sample():
    """Schema dışı birkaç varyasyon üret"""
    data = generate_valid_sample()
    err_type = random.choice(["missing_field", "wrong_type", "bad_timestamp"])

    if err_type == "missing_field":
        data.pop(random.choice(list(data.keys())))
    elif err_type == "wrong_type":
        data["value"] = "not_a_number"
    elif err_type == "bad_timestamp":
        data["ts"] = "invalid-date"

    return data


print("Waiting for validator service to start...")
time.sleep(5)

while True:
    # Missingness → hiç gönderme
    if random.random() < MISSING_PROB:
        print("⚠️ Missing sample — skipped this cycle.")
        time.sleep(SEND_INTERVAL)
        continue

    # Valid / invalid oranına göre seçim
    if random.random() < VALID_RATIO:
        data = generate_valid_sample()
    else:
        data = generate_invalid_sample()
        print("⚠️ Sent intentionally invalid data sample.")

    # GÖNDERİM (Contract’a uygun şema ismi)
    batch = {"schema": "v1.0.0/sensor_timeseries.schema.json", "data": [data]}

    try:
        res = requests.post(URL, json=batch)
        print(res.status_code, res.json())
    except Exception as e:
        print("❌ Connection error:", e)

    time.sleep(SEND_INTERVAL)
