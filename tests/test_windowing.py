from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.pipeline.windowing import WindowingConfig, load_cfg, to_windows


def _dummy_stream(cfg: WindowingConfig):
    dt_ms = 1000.0 / cfg.fs_hz
    base = 1_700_000_000_000.0
    for i in range(cfg.window_size + cfg.stride * 2):
        yield {
            "timestamp": base + i * dt_ms,
            "site_id": "SITE",
            "machine_id_mask": "MCH",
            "values": {cfg.channels[0]: float(i)},
        }


def test_load_cfg_fields():
    cfg = load_cfg("config/lab_config.yaml")
    assert cfg.window_size > 0
    assert cfg.stride > 0
    assert cfg.fs_hz > 0
    assert len(cfg.channels) >= 1


def test_to_windows_basic():
    cfg = load_cfg("config/lab_config.yaml")
    small_cfg = replace(
        cfg, channels=(cfg.channels[0],), resample_strategy=cfg.resample_strategy
    )
    windows = list(to_windows(_dummy_stream(small_cfg), small_cfg))
    assert len(windows) >= 1
    data, meta = windows[0]
    assert data.shape == (len(small_cfg.channels), small_cfg.window_size)
    assert "quality" in meta
    assert meta["window_id"]
