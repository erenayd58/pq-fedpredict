"""
Tests for RUL windowing and labeling pipeline.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.pipeline.rul_labeling import (
    RULWindowingConfig,
    build_windows_from_stream,
    load_timeline_from_json,
    load_windows_from_parquet,
    save_windows_to_parquet,
)


@pytest.fixture
def sample_stream_data(tmp_path):
    """Create a sample stream.jsonl file for testing."""
    stream_file = tmp_path / "stream.jsonl"

    # Generate simple stream data
    records = []
    base_ts = 1_700_000_000_000  # Base timestamp in ms
    fs_hz = 100.0  # Simple 100Hz for testing
    dt_ms = 1000.0 / fs_hz

    for i in range(500):  # 5 seconds worth of data @ 100Hz
        ts_ms = base_ts + i * dt_ms
        record = {
            "timestamp": ts_ms,
            "site_id": "TEST_SITE",
            "machine_id_mask": "TEST_MCH",
            "values": {
                "accel_x": float(np.sin(2 * np.pi * 10 * i / fs_hz)),  # 10 Hz sine wave
                "accel_y": float(np.cos(2 * np.pi * 10 * i / fs_hz)),
                "accel_z": 0.1 * float(np.random.randn()),
                "current": 10.0 + float(np.random.randn()),
                "temp": 25.0 + 0.5 * (i / 100),
                "acoustic": float(np.random.randn() * 0.1),
            },
        }
        records.append(record)

    with open(stream_file, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    return stream_file


@pytest.fixture
def sample_timeline_data(tmp_path):
    """Create a sample timeline.json file for testing."""
    timeline_file = tmp_path / "timeline.json"

    timeline = [[0.0, 2.0, "healthy"], [2.0, 5.0, "F1"]]

    with open(timeline_file, "w") as f:
        json.dump(timeline, f)

    return timeline_file


@pytest.fixture
def sample_run_metadata(tmp_path):
    """Create a sample run_metadata.json file for testing."""
    metadata_file = tmp_path / "run_metadata.json"

    metadata = {
        "run_id": "test_run_001",
        "component": "spindle",
        "timeline_seconds": [[0.0, 2.0, "healthy"], [2.0, 5.0, "F1"]],
        "failure_events": [
            {
                "ts_start": "2023-11-15T10:00:02Z",
                "ts_end": "2023-11-15T10:00:05Z",
                "fault_label": "F1",
                "subsystem": "SPINDLE",
            }
        ],
        "censored": False,
    }

    with open(metadata_file, "w") as f:
        json.dump(metadata, f)

    return metadata_file


@pytest.fixture
def sample_censored_timeline(tmp_path):
    """Create a timeline with no failures (censored)."""
    timeline_file = tmp_path / "timeline_censored.json"

    timeline = [[0.0, 5.0, "healthy"]]

    with open(timeline_file, "w") as f:
        json.dump(timeline, f)

    return timeline_file


@pytest.fixture
def sample_taxonomy():
    """Sample fault taxonomy."""
    return {
        "HEALTHY": 0,
        "F1": 1,
        "F2": 2,
        "F3": 3,
    }


def test_rul_windowing_config():
    """Test RULWindowingConfig creation and validation."""
    config = RULWindowingConfig(
        window_size_s=0.32,
        hop_size_s=0.08,
        fs_hz=6400.0,
        censoring_policy="skip_censored",
        time_unit="seconds",
    )

    assert config.window_size_s == 0.32
    assert config.hop_size_s == 0.08
    assert config.fs_hz == 6400.0
    assert config.censoring_policy == "skip_censored"
    assert config.time_unit == "seconds"


def test_rul_windowing_config_invalid_policy():
    """Test invalid censoring policy raises error."""
    with pytest.raises(ValueError):
        RULWindowingConfig(
            window_size_s=0.32,
            hop_size_s=0.08,
            fs_hz=6400.0,
            censoring_policy="invalid_policy",
        )


def test_rul_windowing_config_invalid_unit():
    """Test invalid time unit raises error."""
    with pytest.raises(ValueError):
        RULWindowingConfig(
            window_size_s=0.32, hop_size_s=0.08, fs_hz=6400.0, time_unit="invalid_unit"
        )


def test_load_timeline_from_json(sample_timeline_data):
    """Test loading timeline from JSON file."""
    timeline = load_timeline_from_json(sample_timeline_data)

    assert len(timeline) == 2
    assert timeline[0] == [0.0, 2.0, "healthy"]
    assert timeline[1] == [2.0, 5.0, "F1"]


def test_load_timeline_from_run_metadata(sample_run_metadata):
    """Test loading timeline from run_metadata.json."""
    timeline = load_timeline_from_json(sample_run_metadata)

    assert len(timeline) == 2
    assert timeline[0] == [0.0, 2.0, "healthy"]
    assert timeline[1] == [2.0, 5.0, "F1"]


def test_load_timeline_invalid_file(tmp_path):
    """Test error handling for non-existent timeline file."""
    with pytest.raises(FileNotFoundError):
        load_timeline_from_json(tmp_path / "nonexistent.json")


def test_load_timeline_invalid_json(tmp_path):
    """Test error handling for invalid JSON in timeline file."""
    bad_file = tmp_path / "bad_timeline.json"
    with open(bad_file, "w") as f:
        f.write("not valid json{")

    with pytest.raises(ValueError):
        load_timeline_from_json(bad_file)


def test_build_windows_basic(sample_stream_data, sample_timeline_data, sample_taxonomy):
    """Test basic window building with RUL labels."""
    df = build_windows_from_stream(
        stream_jsonl_path=sample_stream_data,
        timeline_json_path=sample_timeline_data,
        window_size_s=0.5,  # 50 samples @ 100Hz
        hop_size_s=0.25,  # 25 samples stride
        fault_taxonomy=sample_taxonomy,
        censoring_policy="skip_censored",
        time_unit="seconds",
    )

    # Should have some windows
    assert len(df) > 0

    # Check required columns
    assert "window_id" in df.columns
    assert "X" in df.columns
    assert "y_cls" in df.columns
    assert "y_rul" in df.columns
    assert "label_str" in df.columns

    # Check data types
    assert df["y_cls"].dtype == np.int64 or df["y_cls"].dtype == np.int32

    # Check RUL values
    assert not df["y_rul"].isna().all()  # Should have some valid RUL values


def test_build_windows_censored_skip(
    sample_stream_data, sample_censored_timeline, sample_taxonomy
):
    """Test windowing with censored data and skip_censored policy."""
    df = build_windows_from_stream(
        stream_jsonl_path=sample_stream_data,
        timeline_json_path=sample_censored_timeline,
        window_size_s=0.5,
        hop_size_s=0.25,
        fault_taxonomy=sample_taxonomy,
        censoring_policy="skip_censored",
        time_unit="seconds",
    )

    # With skip_censored, should have no windows (all censored)
    # OR if there are healthy windows before censoring
    # The important thing is no RUL values should be present for censored runs
    if len(df) > 0:
        # All should be healthy
        assert (df["y_cls"] == 0).all()


def test_build_windows_censored_encode_nan(
    sample_stream_data, sample_censored_timeline, sample_taxonomy
):
    """Test windowing with censored data and encode_nan policy."""
    df = build_windows_from_stream(
        stream_jsonl_path=sample_stream_data,
        timeline_json_path=sample_censored_timeline,
        window_size_s=0.5,
        hop_size_s=0.25,
        fault_taxonomy=sample_taxonomy,
        censoring_policy="encode_nan",
        time_unit="seconds",
    )

    # Should have windows
    assert len(df) > 0

    # All RUL values should be NaN (censored)
    assert df["y_rul"].isna().all()


def test_build_windows_time_unit_hours(
    sample_stream_data, sample_timeline_data, sample_taxonomy
):
    """Test RUL computation in hours."""
    df = build_windows_from_stream(
        stream_jsonl_path=sample_stream_data,
        timeline_json_path=sample_timeline_data,
        window_size_s=0.5,
        hop_size_s=0.25,
        fault_taxonomy=sample_taxonomy,
        censoring_policy="skip_censored",
        time_unit="hours",
    )

    if len(df) > 0 and not df["y_rul"].isna().all():
        # RUL values should be much smaller (in hours instead of seconds)
        valid_rul = df["y_rul"].dropna()
        if len(valid_rul) > 0:
            # Since our test data is only 5 seconds, max RUL in hours should be very small
            assert valid_rul.max() < 1.0  # Less than 1 hour


def test_save_and_load_parquet(
    tmp_path, sample_stream_data, sample_timeline_data, sample_taxonomy
):
    """Test saving and loading windows to/from Parquet."""
    # Build windows
    df = build_windows_from_stream(
        stream_jsonl_path=sample_stream_data,
        timeline_json_path=sample_timeline_data,
        window_size_s=0.5,
        hop_size_s=0.25,
        fault_taxonomy=sample_taxonomy,
        censoring_policy="skip_censored",
        time_unit="seconds",
    )

    if len(df) == 0:
        pytest.skip("No windows generated, skipping save/load test")

    # Save
    parquet_file = tmp_path / "windows.parquet"
    save_windows_to_parquet(df, parquet_file)

    assert parquet_file.exists()

    # Load
    df_loaded = load_windows_from_parquet(parquet_file)

    assert len(df_loaded) == len(df)
    assert list(df_loaded.columns) == list(df.columns)


def test_max_records_limit(sample_stream_data, sample_timeline_data, sample_taxonomy):
    """Test max_records parameter limits stream reading."""
    df_full = build_windows_from_stream(
        stream_jsonl_path=sample_stream_data,
        timeline_json_path=sample_timeline_data,
        window_size_s=0.5,
        hop_size_s=0.25,
        fault_taxonomy=sample_taxonomy,
        max_records=None,
    )

    df_limited = build_windows_from_stream(
        stream_jsonl_path=sample_stream_data,
        timeline_json_path=sample_timeline_data,
        window_size_s=0.5,
        hop_size_s=0.25,
        fault_taxonomy=sample_taxonomy,
        max_records=100,  # Only first 100 records
    )

    # Limited should have fewer or equal windows
    assert len(df_limited) <= len(df_full)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
