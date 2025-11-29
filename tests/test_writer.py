from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.pipeline.writer import write_window


def test_write_window_and_index(tmp_path):
    data = np.zeros((2, 4), dtype=np.float32)
    meta = {
        "channels": ["accel_x", "temp"],
        "n_samples": 4,
        "window_id": "demo",
        "site_id": "S",
        "machine_id_mask": "M",
        "window_start_ts": 1_700_000_000_000.0,
    }
    out = tmp_path / "dataset"
    write_window(data, meta, str(out), fmt="npz", compress=True)

    index_path = out / "index.jsonl"
    assert index_path.exists()
    entry = json.loads(index_path.read_text(encoding="utf-8").strip())
    data_path = out / entry["data_relpath"]
    meta_path = out / entry["meta_relpath"]
    assert data_path.exists()
    assert meta_path.exists()
    with np.load(data_path, allow_pickle=False) as npz:
        stored = npz["data"]
    assert stored.shape == data.shape
