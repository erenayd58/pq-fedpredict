"""
RUL (Remaining Useful Life) Windowing and Labeling Pipeline.

This module implements the core windowing pipeline that converts sensor streams
and timelines into window-level datasets with (X, y_cls, y_rul) labels for
multi-task learning in predictive maintenance.

Based on similarity-based RUL modeling as described in MathWorks documentation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.pipeline.windowing import WindowingConfig, load_cfg, to_windows
from src.utils.labeling import (
    compute_rul,
    extract_failure_time_from_timeline,
    map_label_str_to_int,
    resolve_label_from_timeline,
    validate_timeline,
)

logger = logging.getLogger(__name__)


@dataclass
class RULWindowingConfig:
    """Configuration for RUL windowing pipeline."""

    window_size_s: float  # Window duration in seconds
    hop_size_s: float  # Hop/stride duration in seconds
    fs_hz: float  # Target sampling frequency
    censoring_policy: str = "skip_censored"  # "skip_censored" or "encode_nan"
    time_unit: str = "seconds"  # RUL output unit: "seconds" or "hours"

    def __post_init__(self):
        if self.censoring_policy not in {"skip_censored", "encode_nan"}:
            raise ValueError(
                f"Invalid censoring_policy: {self.censoring_policy}. "
                f"Must be 'skip_censored' or 'encode_nan'."
            )
        if self.time_unit not in {"seconds", "hours"}:
            raise ValueError(
                f"Invalid time_unit: {self.time_unit}. "
                f"Must be 'seconds' or 'hours'."
            )


def load_timeline_from_json(timeline_path: Union[str, Path]) -> List[List]:
    """
    Load timeline from JSON file.

    Args:
        timeline_path: Path to timeline.json or run_metadata.json

    Returns:
        Timeline as list of [start, end, label] intervals
    """
    path = Path(timeline_path)
    if not path.exists():
        raise FileNotFoundError(f"Timeline file not found: {timeline_path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Handle both timeline.json and run_metadata.json formats
    if isinstance(data, list):
        # Direct timeline format: [[start, end, label], ...]
        timeline = data
    elif isinstance(data, dict):
        # run_metadata.json format: {timeline_seconds: [...], ...}
        timeline = data.get("timeline_seconds")
        if timeline is None:
            raise ValueError(
                f"No 'timeline_seconds' field found in metadata file: {timeline_path}"
            )
    else:
        raise ValueError(f"Unexpected timeline format in {timeline_path}")

    # Validate timeline
    is_valid, errors = validate_timeline(timeline)
    if not is_valid:
        logger.error(f"Timeline validation failed for {timeline_path}:")
        for error in errors:
            logger.error(f"  - {error}")
        raise ValueError(f"Invalid timeline in {timeline_path}")

    return timeline


def load_stream_from_jsonl(
    stream_path: Union[str, Path], max_records: Optional[int] = None
) -> Iterator[Dict[str, Any]]:
    """
    Load sensor stream from JSONL file.

    Args:
        stream_path: Path to stream.jsonl
        max_records: Optional limit on number of records to read

    Yields:
        Stream records as dictionaries
    """
    path = Path(stream_path)
    if not path.exists():
        raise FileNotFoundError(f"Stream file not found: {stream_path}")

    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
                yield record
                count += 1

                if max_records is not None and count >= max_records:
                    break
            except json.JSONDecodeError as exc:
                logger.warning(
                    f"Failed to parse line {count + 1} in {stream_path}: {exc}"
                )
                continue


def _convert_rul_units(rul_seconds: float, target_unit: str) -> float:
    """Convert RUL from seconds to target unit."""
    if target_unit == "seconds":
        return rul_seconds
    elif target_unit == "hours":
        return rul_seconds / 3600.0
    else:
        raise ValueError(f"Unsupported time_unit: {target_unit}")


def build_windows_from_stream(
    stream_jsonl_path: Union[str, Path],
    timeline_json_path: Union[str, Path],
    window_size_s: float,
    hop_size_s: float,
    fault_taxonomy: Dict[str, int],
    censoring_policy: str = "skip_censored",
    time_unit: str = "seconds",
    windowing_config: Optional[WindowingConfig] = None,
    max_records: Optional[int] = None,
) -> pd.DataFrame:
    """
    Build windowed dataset with RUL labels from stream and timeline.

    This is the main entry point for the RUL labeling pipeline.

    Args:
        stream_jsonl_path: Path to stream.jsonl file
        timeline_json_path: Path to timeline.json or run_metadata.json
        window_size_s: Window duration in seconds
        hop_size_s: Hop/stride duration in seconds
        fault_taxonomy: Fault label to integer mapping (e.g., {"HEALTHY": 0, "F1": 1, ...})
        censoring_policy: How to handle censored runs ("skip_censored" or "encode_nan")
        time_unit: RUL output unit ("seconds" or "hours")
        windowing_config: Optional WindowingConfig object. If None, loads from default config.
        max_records: Optional limit on stream records (for debugging/testing)

    Returns:
        pandas DataFrame with columns:
            - window_id: Unique window identifier
            - X: Window data array (C x W)
            - y_cls: Integer fault class (0-24)
            - y_rul: RUL value (float or NaN)
            - t_start: Window start timestamp (ms)
            - t_center: Window center timestamp (ms)
            - t_end: Window end timestamp (ms)
            - label_str: Fault label string
            - subsystem: Subsystem string
            - ... (other metadata)
    """
    # Load timeline
    timeline = load_timeline_from_json(timeline_json_path)

    # Extract failure time
    t_fail = extract_failure_time_from_timeline(timeline)
    is_censored = t_fail is None

    if is_censored:
        logger.info(f"Run is censored (no failure events in timeline)")
    else:
        logger.info(f"Failure detected at t={t_fail:.2f}s")

    # Load windowing config
    if windowing_config is None:
        windowing_config = load_cfg()

    # Get base timestamp from first record (for relative time calculation)
    # Read just the first record to avoid loading entire stream into memory
    base_timestamp_ms = None
    for first_record in load_stream_from_jsonl(stream_jsonl_path, max_records=1):
        from src.pipeline.windowing import _parse_timestamp

        base_timestamp_ms = _parse_timestamp(
            first_record.get("timestamp") or first_record.get("ts")
        )
        break

    if base_timestamp_ms is None:
        logger.error("Empty stream, no records to process")
        return pd.DataFrame()

    logger.info(
        f"Base timestamp: {base_timestamp_ms:.3f}ms (for relative time calculation)"
    )

    # Load stream as iterator (don't load all into memory!)
    stream_iter = load_stream_from_jsonl(stream_jsonl_path, max_records=max_records)

    # Create labeler function for windowing
    def labeler(
        window_start_ts: float, window_end_ts: float, meta: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Label a window with fault class and RUL."""
        # Convert absolute timestamp (ms) to relative time (seconds from run start)
        t_start_s = (window_start_ts - base_timestamp_ms) / 1000.0
        t_end_s = (window_end_ts - base_timestamp_ms) / 1000.0
        t_center_s = (t_start_s + t_end_s) / 2.0

        # Resolve fault label from timeline
        label_str = resolve_label_from_timeline(t_center_s, timeline)

        # Map to integer class
        try:
            y_cls = map_label_str_to_int(label_str, {"fault_labels": fault_taxonomy})
        except KeyError:
            logger.warning(
                f"Unknown fault label '{label_str}' at t={t_center_s:.2f}s, skipping window"
            )
            return None

        # Compute RUL
        rul_seconds = compute_rul(t_center_s, t_fail, clip_negative=True)

        # Handle censored runs
        if rul_seconds is None:
            if censoring_policy == "skip_censored":
                # Skip this window entirely
                return None
            elif censoring_policy == "encode_nan":
                y_rul = np.nan
            else:
                raise ValueError(f"Invalid censoring_policy: {censoring_policy}")
        else:
            y_rul = _convert_rul_units(rul_seconds, time_unit)

        return {
            "y_cls": y_cls,
            "y_rul": y_rul,
            "label_str": label_str,
            "t_center": t_center_s,
        }

    # Run windowing with labeler
    windows = list(to_windows(stream_iter, windowing_config, labeler=labeler))

    if not windows:
        logger.warning("No windows generated from stream")
        return pd.DataFrame()

    logger.info(f"Generated {len(windows)} labeled windows")

    # Convert to DataFrame
    records = []
    for window_data, window_meta in windows:
        record = {
            "window_id": window_meta.get("window_id"),
            "X": window_data,  # (C x W) array
            "y_cls": window_meta.get("y_cls"),
            "y_rul": window_meta.get("y_rul"),
            "t_start": window_meta.get("window_start_ts"),
            "t_center": window_meta.get("t_center", 0.0) * 1000.0,  # Convert back to ms
            "t_end": window_meta.get("window_end_ts"),
            "label_str": window_meta.get("label_str"),
            "site_id": window_meta.get("site_id"),
            "machine_id_mask": window_meta.get("machine_id_mask"),
            "fs_hz": window_meta.get("fs_hz"),
            "channels": window_meta.get("channels"),
            "quality": window_meta.get("quality"),
        }
        records.append(record)

    df = pd.DataFrame(records)

    # Log statistics
    if "y_cls" in df.columns:
        class_counts = df["y_cls"].value_counts().to_dict()
        logger.info(f"Class distribution: {class_counts}")

    if "y_rul" in df.columns:
        valid_rul = df["y_rul"].dropna()
        if len(valid_rul) > 0:
            logger.info(
                f"RUL statistics: min={valid_rul.min():.2f}, "
                f"max={valid_rul.max():.2f}, mean={valid_rul.mean():.2f} {time_unit}"
            )

    return df


def save_windows_to_parquet(
    df: pd.DataFrame, output_path: Union[str, Path], compression: str = "snappy"
) -> None:
    """
    Save windowed dataset to Parquet file.

    Args:
        df: DataFrame with windowed data
        output_path: Output parquet file path
        compression: Compression algorithm ("snappy", "gzip", etc.")
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Convert X arrays to bytes for Parquet serialization
    # PyArrow can't handle nested numpy arrays directly
    df_copy = df.copy()

    if "X" in df_copy.columns:
        # Serialize numpy arrays to bytes
        import pickle

        df_copy["X"] = df_copy["X"].apply(lambda x: pickle.dumps(x, protocol=4))

    if "channels" in df_copy.columns:
        # Convert list to string for Parquet
        df_copy["channels"] = df_copy["channels"].apply(
            lambda x: ",".join(x) if isinstance(x, list) else x
        )

    if "quality" in df_copy.columns:
        # Convert dict to string for Parquet
        df_copy["quality"] = df_copy["quality"].apply(
            lambda x: str(x) if isinstance(x, dict) else x
        )

    df_copy.to_parquet(path, compression=compression, index=False)
    logger.info(f"Saved {len(df)} windows to {path}")


def load_windows_from_parquet(input_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load windowed dataset from Parquet file.

    Args:
        input_path: Input parquet file path

    Returns:
        DataFrame with windowed data
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Windows file not found: {input_path}")

    df = pd.read_parquet(path)

    # Deserialize X arrays from bytes
    if "X" in df.columns and len(df) > 0:
        import pickle

        first_val = df["X"].iloc[0]
        if isinstance(first_val, bytes):
            df["X"] = df["X"].apply(pickle.loads)

    # Convert channels back to list
    if "channels" in df.columns and len(df) > 0:
        first_val = df["channels"].iloc[0]
        if isinstance(first_val, str):
            df["channels"] = df["channels"].apply(
                lambda x: x.split(",") if isinstance(x, str) else x
            )

    logger.info(f"Loaded {len(df)} windows from {path}")

    return df


# CLI entry point
def main():
    """Command-line interface for RUL windowing pipeline."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Build windowed dataset with RUL labels from sensor stream and timeline."
    )
    parser.add_argument("--stream", required=True, help="Path to stream.jsonl file")
    parser.add_argument(
        "--timeline", required=True, help="Path to timeline.json or run_metadata.json"
    )
    parser.add_argument("--out", required=True, help="Output path for windows.parquet")
    parser.add_argument(
        "--window-size",
        type=float,
        default=0.32,
        help="Window size in seconds (default: 0.32s = 2048 samples @ 6400Hz)",
    )
    parser.add_argument(
        "--hop-size",
        type=float,
        default=0.08,
        help="Hop size in seconds (default: 0.08s = 512 samples @ 6400Hz)",
    )
    parser.add_argument(
        "--censoring-policy",
        choices=["skip_censored", "encode_nan"],
        default="skip_censored",
        help="How to handle censored runs (default: skip_censored)",
    )
    parser.add_argument(
        "--time-unit",
        choices=["seconds", "hours"],
        default="seconds",
        help="RUL output unit (default: seconds)",
    )
    parser.add_argument(
        "--config",
        default="config/lab_config.yaml",
        help="Windowing config file (default: config/lab_config.yaml)",
    )
    parser.add_argument(
        "--taxonomy",
        help="Optional path to fault taxonomy JSON (default: src/config/fault_taxonomy.json)",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        help="Optional limit on stream records (for debugging)",
    )

    args = parser.parse_args()

    # Load fault taxonomy
    from src.utils.labeling import load_fault_taxonomy

    if args.taxonomy:
        taxonomy_dict = load_fault_taxonomy(args.taxonomy)
    else:
        taxonomy_dict = load_fault_taxonomy()

    fault_taxonomy = taxonomy_dict["fault_labels"]

    # Load base windowing config
    windowing_config = load_cfg(args.config)

    # Override with command-line window size and hop (stride)
    # Convert from seconds to samples based on fs_hz
    window_size_samples = int(args.window_size * windowing_config.fs_hz)
    hop_size_samples = int(args.hop_size * windowing_config.fs_hz)

    # Create updated config with command-line args
    from src.pipeline.windowing import WindowingConfig

    windowing_config = WindowingConfig(
        window_size=window_size_samples,
        stride=hop_size_samples,
        fs_hz=windowing_config.fs_hz,
        channels=windowing_config.channels,
        resample_strategy=windowing_config.resample_strategy,
        reject_on_jitter=windowing_config.reject_on_jitter,
        jitter_tolerance_ms=windowing_config.jitter_tolerance_ms,
    )

    # Build windows
    df = build_windows_from_stream(
        stream_jsonl_path=args.stream,
        timeline_json_path=args.timeline,
        window_size_s=args.window_size,
        hop_size_s=args.hop_size,
        fault_taxonomy=fault_taxonomy,
        censoring_policy=args.censoring_policy,
        time_unit=args.time_unit,
        windowing_config=windowing_config,
        max_records=args.max_records,
    )

    if df.empty:
        logger.error("No windows generated, exiting")
        return 1

    # Save to Parquet
    save_windows_to_parquet(df, args.out)

    logger.info("RUL windowing pipeline completed successfully")
    return 0


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    sys.exit(main())
