from __future__ import annotations

import json
from datetime import datetime

from src.pipeline.windowing import load_cfg
from src.scripts.gen_synth import SynthArgs, build_streams


def _make_args(
    hours: float = 0.001, seed: int = 123, label_source: str = "timeline"
) -> SynthArgs:
    return SynthArgs(
        cfg="config/config.yaml",
        out=None,
        hours=hours,
        clients=1,
        seed=seed,
        rpm=2800.0,
        load=0.75,
        teeth=6,
        label_source=label_source,
    )


def test_build_streams_deterministic():
    cfg = load_cfg("config/config.yaml")
    args = _make_args()
    streams_a = build_streams(cfg, args)
    streams_b = build_streams(cfg, args)
    gen_a = streams_a["client_01"]()
    gen_b = streams_b["client_01"]()
    for i in range(1000):
        rec_a = next(gen_a)
        rec_b = next(gen_b)
        assert rec_a == rec_b, f"diverged at record {i}"


def test_stream_timestamps_monotonic():
    cfg = load_cfg("config/config.yaml")
    args = _make_args(hours=0.0005, seed=42, label_source="scheduler")
    streams = build_streams(cfg, args)
    gen = streams["client_01"]()
    timestamps = []
    for _ in range(2000):
        rec = next(gen)
        ts = rec.get("ts") or rec.get("timestamp")
        if isinstance(ts, str) and ts.endswith("Z"):
            ts = ts.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(ts)
        timestamps.append(parsed)
    assert all(timestamps[i] < timestamps[i + 1] for i in range(len(timestamps) - 1))


def test_stream_channels_match_config():
    cfg = load_cfg("config/config.yaml")
    args = _make_args(hours=0.0002, seed=7)
    streams = build_streams(cfg, args)
    rec = next(streams["client_01"]())
    assert list(rec["values"].keys()) == list(cfg.channels)
    meta = rec.get("meta", {})
    assert meta.get("label_hint") in {"healthy", "F1", "F2", "F3", "F4", "F5", "F6"}
