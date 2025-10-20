import requests, json, random, datetime, time

URL = "http://validator:8000/validate"

# --- Parametreler ---
VALID_RATIO = 0.9          # %90 valid, %10 invalid örnek
NOISE_LEVEL = 0.05          # ±%5 ölçüm hatası
TIMESTAMP_JITTER = 0.3      # ±0.3 saniye timestamp jitter
MISSING_PROB = 0.05         # %5 olasılıkla eksik örnek
SEND_INTERVAL = 2           # 2 saniyede bir gönderim

def jitter_timestamp():
    """timestamp jitter uygula (±0.3s)"""
    now = datetime.datetime.utcnow()
    jitter = random.uniform(-TIMESTAMP_JITTER, TIMESTAMP_JITTER)
    return (now + datetime.timedelta(seconds=jitter)).isoformat() + "Z"

def noisy_value(true_val):
    """ölçüme ±%5 noise uygula"""
    noise = random.uniform(-NOISE_LEVEL, NOISE_LEVEL)
    return round(true_val * (1 + noise), 3)

def generate_valid_data():
    """Contract’a %100 uyan veri üret"""
    # Match schema enum: ["accel","current","temp","acoustic"]
    sensors = [
        ("accel", "m/s2", 6400, random.uniform(2.5, 3.5)),
        ("temp", "°C", 1, random.uniform(25, 45)),
        ("current", "A", 100, random.uniform(10, 20)),
        ("acoustic", "dB", 44100, random.uniform(60, 80))
    ]
    s = random.choice(sensors)
    return {
        "schema_ver": "dc/v1.0.0",          # Şemayla birebir uyumlu
        "record_type": "sensor_timeseries", # Şemadaki const ile eşleşiyor
    "site_id": "YTU01",                 # ASCII karakterlerle (UTF8 değil)
    # machine_id_mask must match ^[A-Z0-9]{6,12}$ per schema (no underscore)
    "machine_id_mask": "CNC001",
        "subsystem": "axisX",
        "sensor_type": s[0],
        "unit": s[1],
        "fs_hz": s[2],
        "ts": jitter_timestamp(),
        "seq": random.randint(0, 10000),
        "value": noisy_value(s[3])
    }

def generate_invalid_data():
    """Schema dışı birkaç varyasyon üret"""
    data = generate_valid_data()
    err_type = random.choice(["missing_field", "wrong_type", "bad_timestamp"])
    
    if err_type == "missing_field":
        data.pop(random.choice(list(data.keys())))
    elif err_type == "wrong_type":
        data["fs_hz"] = "not_a_number"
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
        data = generate_valid_data()
    else:
        data = generate_invalid_data()
        print("⚠️ Sent intentionally invalid data sample.")

    # GÖNDERİM (Contract’a uygun şema ismi)
    batch = {"schema": "v1.0.0/sensor_timeseries.schema.json", "data": [data]}

    try:
        res = requests.post(URL, json=batch)
        print(res.status_code, res.json())
    except Exception as e:
        print("❌ Connection error:", e)

    time.sleep(SEND_INTERVAL)
