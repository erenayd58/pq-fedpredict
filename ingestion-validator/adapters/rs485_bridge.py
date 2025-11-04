import json
import struct
import requests

VALIDATOR_URL = "http://localhost:8000/validate_batch?schema=sensor_timeseries.schema.json"


def parse_rs485_frame(frame: bytes) -> dict:
    """
    Basit RS-485 çerçevesini çözer.
    Frame formatı: [HEADER:2 B] [ID:1 B] [VALUE:4 B float] [CRC:1 B]
    """
    header = frame[:2].decode()
    device_id = frame[2]
    value = struct.unpack("<f", frame[3:7])[0]
    crc = frame[7]
    calc_crc = sum(frame[:-1]) % 256
    if crc != calc_crc:
        raise ValueError("CRC mismatch")

    return {
        "schema_ver": "dc/v1.0.0",
        "record_type": "sensor_timeseries",
        "site_id": "SITE01",
        "machine_id_mask": f"DEVICE{device_id}",
        "subsystem": "spindle",
        "sensor_type": "temp",
        "unit": "C",
        "fs_hz": 1000,
        "ts": "2025-10-29T21:00:00Z",
        "seq": 1,
        "value": round(value, 2)
    }


def send_to_validator(records):
    """JSON kayıt listesini validator’a gönderir."""
    payload_file = "temp_batch.jsonl"
    with open(payload_file, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    with open(payload_file, "rb") as f:
        resp = requests.post(VALIDATOR_URL, files={"file": ("batch.jsonl", f, "application/jsonl")})
    print("Response:", resp.status_code, resp.text)


if __name__ == "__main__":
    # 🔧 örnek frame oluştur (header = 'ST', id = 1, value = 32.5)
    header = b"ST"
    device_id = bytes([1])
    value = struct.pack("<f", 32.5)
    temp_frame = header + device_id + value
    crc = bytes([sum(temp_frame) % 256])
    frame = temp_frame + crc

    record = parse_rs485_frame(frame)
    print("Parsed frame:", record)
    send_to_validator([record])
