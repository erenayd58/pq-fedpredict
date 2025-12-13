from app.utils import load_schema
from app.validator import split_valid_invalid


def test_split_valid_invalid():
    schema = load_schema("v1.0.0/sensor_reading.json")
    batch = [
        {"device_id": "A", "ts": "2025-10-12T12:00:00Z", "axis": "x", "value": 1.0},
        {"device_id": "", "ts": "bad", "axis": "q", "value": "x"},
    ]
    valids, invalids = split_valid_invalid(batch, schema)
    assert len(valids) == 1
    assert len(invalids) == 1
