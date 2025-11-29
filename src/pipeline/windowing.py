from __future__ import annotations

import datetime as _dt
import logging
import math
import uuid
from collections import Counter
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
import yaml

logger = logging.getLogger(__name__)

DEFAULT_CHANNELS = (
    "accel_x",
    "accel_y",
    "accel_z",
    "current",
    "temp",
    "acoustic",
)

_DEFAULT_STRATEGY = {
    "accel": "linear",
    "acoustic": "linear",
    "current": "linear",
    "temp": "zoh",
    "default": "linear",
}


@dataclass(frozen=True)
class WindowingConfig:
    """Configuration holder for the windowing pipeline."""

    window_size: int
    stride: int
    fs_hz: float
    channels: Sequence[str]
    resample_strategy: Mapping[str, str]
    reject_on_jitter: bool = False
    jitter_tolerance_ms: float = 50.0

    @property
    def dt_ms(self) -> float:
        return 1000.0 / float(self.fs_hz)

    @property
    def window_span_ms(self) -> float:
        return (self.window_size - 1) * self.dt_ms

    @property
    def stride_ms(self) -> float:
        return self.stride * self.dt_ms

    def strategy_for(self, channel: str) -> str:
        """Return the resampling strategy for a given channel."""
        lowered = channel.lower()
        prefix = lowered.split("_", 1)[0]
        for key in (lowered, prefix, "default"):
            method = self.resample_strategy.get(key)
            if method:
                return method
        return "linear"


Window = Tuple[np.ndarray, Dict[str, Any]]
LabelerFn = Callable[[float, float, Dict[str, Any]], Optional[Dict[str, Any]]]

_WINDOW_NS = uuid.UUID("3ace5d68-9663-4541-97c2-11c9c88b1697")


def _build_config(mapping: Dict[str, Any]) -> WindowingConfig:
    required = {"window_size", "stride", "fs_hz", "channels"}
    missing = required - mapping.keys()
    if missing:
        raise KeyError(f"Missing config keys: {sorted(missing)}")

    raw_strategy = mapping.get("resample_strategy") or {}
    if not isinstance(raw_strategy, dict):
        raise TypeError("resample_strategy must be a mapping of channel->method.")

    normalised_strategy: Dict[str, str] = {}
    for key, value in raw_strategy.items():
        method = str(value).lower()
        if method not in {"linear", "zoh"}:
            raise ValueError(
                f"Unsupported resampling method '{value}' for key '{key}'."
            )
        normalised_strategy[str(key).lower()] = method
    strategy = {**_DEFAULT_STRATEGY, **normalised_strategy}

    channels = mapping["channels"]
    if isinstance(channels, str):
        channels = [channels]

    stride = max(int(mapping["stride"]), 1)

    return WindowingConfig(
        window_size=int(mapping["window_size"]),
        stride=stride,
        fs_hz=float(mapping["fs_hz"]),
        channels=tuple(channels),
        resample_strategy=strategy,
        reject_on_jitter=bool(mapping.get("reject_on_jitter", False)),
        jitter_tolerance_ms=float(mapping.get("jitter_tolerance_ms", 50.0)),
    )


def _derive_mapping_from_legacy(raw: Dict[str, Any]) -> Dict[str, Any]:
    dataset = raw.get("dataset") or {}
    data = raw.get("data") or {}

    window_size = dataset.get("window_size") or raw.get("window_size")
    if window_size is None:
        raise KeyError("window_size missing in configuration.")
    window_size = int(window_size)

    if "stride" in dataset:
        stride = int(dataset["stride"])
    elif "stride" in raw:
        stride = int(raw["stride"])
    else:
        overlap = dataset.get("overlap", 0.0)
        try:
            overlap = float(overlap)
        except (TypeError, ValueError):
            overlap = 0.0
        stride = int(round(window_size * max(0.0, 1.0 - overlap)))
    if stride <= 0:
        stride = window_size

    fs = (
        dataset.get("target_fs")
        or data.get("sampling_hz")
        or raw.get("fs_hz")
        or 6400.0
    )

    channels = dataset.get("channels") or raw.get("channels") or list(DEFAULT_CHANNELS)
    if isinstance(channels, str):
        channels = [channels]

    mapping = {
        "window_size": window_size,
        "stride": stride,
        "fs_hz": fs,
        "channels": channels,
        "resample_strategy": raw.get("resample_strategy")
        or dataset.get("resample_strategy")
        or {},
        "reject_on_jitter": raw.get("reject_on_jitter", False),
        "jitter_tolerance_ms": raw.get("jitter_tolerance_ms", 50.0),
    }
    return mapping


def load_cfg(path: str = "config/lab_config.yaml") -> WindowingConfig:
    """Load configuration from lab or legacy config file."""
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise TypeError(f"Configuration file {path} must contain a mapping.")

    base_keys = {"window_size", "stride", "fs_hz", "channels"}
    if base_keys.issubset(raw.keys()):
        mapping = raw
    else:
        mapping = _derive_mapping_from_legacy(raw)
    return _build_config(mapping)


def load_config(path: str = "config/lab_config.yaml") -> WindowingConfig:
    """Backward-compatible loader retained for existing callers."""
    return load_cfg(path)


@dataclass
class _Sample:
    timestamp_ms: float
    values: Mapping[str, Any]
    site_id: str
    machine_id_mask: str
    meta: Dict[str, Any]


def _parse_timestamp(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, _dt.datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=_dt.timezone.utc)
        return value.timestamp() * 1000.0
    if isinstance(value, str):
        try:
            if value.endswith("Z"):
                value = value[:-1] + "+00:00"
            dt_obj = _dt.datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"Unsupported timestamp format: {value}") from exc
        if dt_obj.tzinfo is None:
            dt_obj = dt_obj.replace(tzinfo=_dt.timezone.utc)
        return dt_obj.timestamp() * 1000.0
    raise TypeError(f"Unsupported timestamp type: {type(value)!r}")


def _normalise_record(
    record: Mapping[str, Any], cfg: WindowingConfig
) -> Optional[_Sample]:
    ts = record.get("timestamp") or record.get("ts")
    if ts is None:
        logger.warning("Skipping record without timestamp: %s", record)
        return None
    timestamp_ms = _parse_timestamp(ts)

    values = record.get("values")
    if values is None:
        values = {ch: record.get(ch) for ch in cfg.channels if ch in record}
    else:
        values = dict(values)

    site_id = record.get("site_id", record.get("site", "UNKNOWN_SITE"))
    machine_id = (
        record.get("machine_id_mask") or record.get("machine_id") or "UNKNOWN_MACHINE"
    )

    meta_keys = set(record.keys()) - {
        "timestamp",
        "ts",
        "values",
        "site_id",
        "site",
        "machine_id",
        "machine_id_mask",
    }
    meta = {k: record[k] for k in meta_keys}

    return _Sample(
        timestamp_ms=timestamp_ms,
        values=values,
        site_id=site_id,
        machine_id_mask=machine_id,
        meta=meta,
    )


def make_window_id(
    site_id: str,
    machine_id_mask: str,
    start_ts: float,
    end_ts: float,
    channels: Sequence[str],
) -> str:
    seed = (
        f"{site_id}|{machine_id_mask}|{start_ts:.3f}|{end_ts:.3f}|{','.join(channels)}"
    )
    return uuid.uuid5(_WINDOW_NS, seed).hex


def align_and_resample(
    records: Sequence[_Sample], cfg: WindowingConfig, window_start_ts: float
) -> Tuple[np.ndarray, np.ndarray, bool]:
    dt_ms = cfg.dt_ms
    target_ts = window_start_ts + np.arange(cfg.window_size, dtype=np.float64) * dt_ms
    matrix = np.full((len(cfg.channels), cfg.window_size), np.nan, dtype=np.float32)
    resampled = False
    alignment_tol = max(1e-3, cfg.dt_ms * 0.1)

    for row_idx, channel in enumerate(cfg.channels):
        ts_list: List[float] = []
        val_list: List[float] = []
        for rec in records:
            if channel in rec.values and rec.values[channel] is not None:
                try:
                    val_list.append(float(rec.values[channel]))
                    ts_list.append(rec.timestamp_ms)
                except (TypeError, ValueError):
                    continue
        if not ts_list:
            continue
        times = np.array(ts_list, dtype=np.float64)
        values = np.array(val_list, dtype=np.float64)
        mask = (times >= target_ts[0] - dt_ms) & (times <= target_ts[-1] + dt_ms)
        times = times[mask]
        values = values[mask]
        if not len(times):
            continue
        order = np.argsort(times, kind="mergesort")
        times = times[order]
        values = values[order]
        unique_times, unique_idx = np.unique(times, return_index=True)
        times = unique_times
        values = values[unique_idx]
        method = cfg.strategy_for(channel)
        aligned = times.size == cfg.window_size and np.allclose(
            times, target_ts, atol=alignment_tol
        )
        if method == "zoh":
            resampled = True
            hold = np.full(cfg.window_size, np.nan, dtype=np.float32)
            idxs = np.searchsorted(times, target_ts, side="right") - 1
            valid = idxs >= 0
            if valid.any():
                idxs = np.clip(idxs, 0, len(values) - 1)
                hold[valid] = values[idxs[valid]].astype(np.float32, copy=False)
            matrix[row_idx, :] = hold
        elif method == "linear":
            if aligned and values.size >= cfg.window_size:
                matrix[row_idx, :] = values[: cfg.window_size].astype(
                    np.float32, copy=False
                )
            elif times.size >= 2:
                resampled = True
                interpolated = np.interp(
                    target_ts,
                    times,
                    values,
                    left=float(values[0]),
                    right=float(values[-1]),
                )
                matrix[row_idx, :] = interpolated.astype(np.float32, copy=False)
            else:
                resampled = True
                matrix[row_idx, :] = np.full(
                    cfg.window_size, float(values[0]), dtype=np.float32
                )
        else:
            resampled = True
            lval = float(values[0])
            rval = float(values[-1])
            interpolated = np.interp(target_ts, times, values, left=lval, right=rval)
            matrix[row_idx, :] = interpolated.astype(np.float32, copy=False)
    return matrix, target_ts, resampled


def compute_quality(
    window_data: np.ndarray,
    records: Sequence[_Sample],
    target_ts: np.ndarray,
    cfg: WindowingConfig,
    resampled: bool,
) -> Dict[str, Any]:
    total = window_data.size
    missing = int(np.isnan(window_data).sum())
    missing_pct = float(missing * 100.0 / total)
    per_channel_pct = {
        channel: float(
            np.isnan(window_data[idx]).sum() * 100.0 / max(window_data.shape[1], 1)
        )
        for idx, channel in enumerate(cfg.channels)
    }

    lower, upper = target_ts[0], target_ts[-1]
    ts = np.array(
        [
            rec.timestamp_ms
            for rec in records
            if lower - cfg.dt_ms <= rec.timestamp_ms <= upper + cfg.dt_ms
        ],
        dtype=np.float64,
    )
    jitter_ms = 0.0
    if ts.size >= 2:
        diffs = np.diff(ts)
        jitter_ms = float(np.max(np.abs(diffs - cfg.dt_ms)))

    return {
        "missing_pct": missing_pct,
        "missing_by_channel": per_channel_pct,
        "jitter_ms": jitter_ms,
        "resampled": bool(resampled),
    }


def to_windows(
    stream_iter: Iterable[Mapping[str, Any]],
    cfg: WindowingConfig,
    labeler: Optional[LabelerFn] = None,
) -> Iterator[Window]:
    reject_counts: Counter[str] = Counter()
    produced = 0
    buffer: List[_Sample] = []
    next_window_start: Optional[float] = None

    def drain_ready_windows() -> Iterator[Window]:
        nonlocal buffer, next_window_start, produced
        while buffer and next_window_start is not None:
            window_end_ts = next_window_start + cfg.window_span_ms
            if buffer[-1].timestamp_ms + cfg.jitter_tolerance_ms < window_end_ts:
                break
            relevant = [
                rec
                for rec in buffer
                if next_window_start - cfg.dt_ms
                <= rec.timestamp_ms
                <= window_end_ts + cfg.dt_ms
            ]
            if not relevant:
                reject_counts["empty_window"] += 1
                next_window_start += cfg.stride_ms
                continue
            data, target_ts, resampled = align_and_resample(
                relevant, cfg, next_window_start
            )
            quality = compute_quality(data, relevant, target_ts, cfg, resampled)
            reject_reason: Optional[str] = None
            if cfg.reject_on_jitter and quality["jitter_ms"] > cfg.jitter_tolerance_ms:
                reject_reason = "jitter_exceeded"
            elif math.isclose(quality["missing_pct"], 100.0, abs_tol=1e-6):
                reject_reason = "fully_missing"
            if reject_reason:
                reject_counts[reject_reason] += 1
            else:
                first = relevant[0]
                meta: Dict[str, Any] = {
                    "window_id": make_window_id(
                        first.site_id,
                        first.machine_id_mask,
                        target_ts[0],
                        target_ts[-1],
                        cfg.channels,
                    ),
                    "site_id": first.site_id,
                    "machine_id_mask": first.machine_id_mask,
                    "fs_hz": cfg.fs_hz,
                    "channels": list(cfg.channels),
                    "window_start_ts": target_ts[0],
                    "window_end_ts": target_ts[-1],
                    "n_samples": cfg.window_size,
                    "quality": quality,
                }
                meta.update(first.meta)
                if labeler is not None:
                    try:
                        labels = labeler(target_ts[0], target_ts[-1], meta.copy())
                    except Exception as exc:  # pragma: no cover - defensive
                        logger.exception(
                            "Labeler failed for window %s: %s", meta["window_id"], exc
                        )
                        labels = None
                    if labels:
                        meta.update(labels)
                produced += 1
                yield data, meta
            next_window_start += cfg.stride_ms
            cutoff = next_window_start - cfg.dt_ms
            buffer = [rec for rec in buffer if rec.timestamp_ms >= cutoff]
            if not buffer:
                next_window_start = None

    try:
        logger.info(
            "Starting windowing: window=%d stride=%d fs=%.2fHz channels=%d",
            cfg.window_size,
            cfg.stride,
            cfg.fs_hz,
            len(cfg.channels),
        )
        for record in stream_iter:
            if not isinstance(record, Mapping):
                logger.warning("Unsupported record type (%s); skipping", type(record))
                reject_counts["invalid_record"] += 1
                continue
            sample = _normalise_record(record, cfg)
            if sample is None:
                reject_counts["missing_timestamp"] += 1
                continue
            if buffer:
                delta = sample.timestamp_ms - buffer[-1].timestamp_ms
                if delta <= 0:
                    reject_counts["non_monotonic"] += 1
                    logger.warning("Non-monotonic timestamp detected; buffer reset")
                    buffer = []
                    next_window_start = None
                elif delta > cfg.dt_ms + cfg.jitter_tolerance_ms:
                    yield from drain_ready_windows()
                    if buffer:
                        reject_counts["time_gap"] += 1
                    buffer = []
                    next_window_start = None
            buffer.append(sample)
            if next_window_start is None:
                next_window_start = sample.timestamp_ms
            yield from drain_ready_windows()
        yield from drain_ready_windows()
        if buffer:
            reject_counts["trailing_tail"] += 1
    finally:
        logger.info(
            "Windowing finished. produced=%d rejects=%s",
            produced,
            dict(reject_counts),
        )


def _example_stream(
    fs_hz: float, duration_s: int, channels: Sequence[str]
) -> Iterator[Dict[str, Any]]:
    dt = 1.0 / fs_hz
    base_ts = _dt.datetime(2025, 1, 1, tzinfo=_dt.timezone.utc).timestamp() * 1000.0
    total = int(duration_s * fs_hz)
    for idx in range(total):
        timestamp_ms = base_ts + idx * dt * 1000.0
        yield {
            "timestamp": timestamp_ms,
            "site_id": "SITE_A",
            "machine_id_mask": "MCH001",
            "values": {ch: float(idx) for ch in channels},
        }


if __name__ == "__main__":  # pragma: no cover - simple sanity check
    cfg = load_cfg()
    stream = _example_stream(cfg.fs_hz, duration_s=10, channels=cfg.channels)
    windows = list(to_windows(stream, cfg))
    expected = 1 + max(0, int(((cfg.fs_hz * 10) - cfg.window_size) // cfg.stride))
    assert (
        len(windows) == expected
    ), f"Unexpected window count {len(windows)} != {expected}"
    print(f"Generated {len(windows)} windows from 10s stream at {cfg.fs_hz}Hz.")
