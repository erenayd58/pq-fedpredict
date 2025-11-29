from __future__ import annotations

"""
Streaming-aware window scaling utilities for PQ-FedPredict Labor Bench.

Example:
    scaler = WindowScaler(mode_by_channel={"accel": "standard", "acoustic": "robust"})
    scaler.fit(windows_iter, max_windows=200)
    Xs = scaler.transform(data, meta)
    scaler.save("artifacts/scaler.json")
    scaler = WindowScaler.load("artifacts/scaler.json")
    Xs_inv = scaler.inverse_transform(Xs, meta)
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

Window = Tuple[np.ndarray, Dict[str, Any]]

EPS_DEFAULT = 1e-8
ROBUST_SCALE = 1.4826
SUPPORTED_MODES = {"none", "standard", "robust", "minmax"}
ROBUST_MAX_SAMPLES_PER_CHANNEL = 200_000


def _safe_div(numerator: float, denominator: float, eps: float) -> float:
    if not np.isfinite(denominator) or abs(denominator) < eps:
        denominator = eps
    return numerator / denominator


def _normalize_mapping(mapping: Optional[Dict[str, str]]) -> Dict[str, str]:
    if not mapping:
        return {}
    return {str(key).lower(): str(value).lower() for key, value in mapping.items()}


def _normalize_clip(
    mapping: Optional[Dict[str, Tuple[float, float]]],
) -> Dict[str, Tuple[float, float]]:
    if not mapping:
        return {}
    normalized: Dict[str, Tuple[float, float]] = {}
    for key, value in mapping.items():
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError(
                f"clip range for '{key}' must be tuple or list with two elements"
            )
        lo, hi = float(value[0]), float(value[1])
        if lo > hi:
            raise ValueError(f"clip lower bound greater than upper for '{key}'")
        normalized[str(key).lower()] = (lo, hi)
    return normalized


def _update_standard_online(stats: Dict[str, Any], values: np.ndarray) -> None:
    if values.size == 0:
        return
    new_count = float(values.size)
    new_mean = float(np.mean(values))
    centered = values - new_mean
    new_m2 = float(np.sum(centered * centered))

    count = float(stats["count"])
    if count == 0:
        stats["count"] = int(new_count)
        stats["mean"] = new_mean
        stats["M2"] = new_m2
        return

    total = count + new_count
    delta = new_mean - stats["mean"]
    stats["mean"] = stats["mean"] + delta * (new_count / total)
    stats["M2"] = stats["M2"] + new_m2 + delta * delta * (count * new_count / total)
    stats["count"] = int(total)


def _update_minmax(stats: Dict[str, Any], values: np.ndarray) -> None:
    if values.size == 0:
        return
    new_min = float(np.min(values))
    new_max = float(np.max(values))
    if stats.get("min") is None or new_min < stats["min"]:
        stats["min"] = new_min
    if stats.get("max") is None or new_max > stats["max"]:
        stats["max"] = new_max


class WindowScaler:
    """Channel-wise streaming scaler with optional per-channel configurations.

    Notes:
        - Providing ``mode_by_channel`` with a ``"default"`` key overrides ``global_default``.
    """

    def __init__(
        self,
        mode_by_channel: Optional[Dict[str, str]] = None,
        clip: Optional[Dict[str, Tuple[float, float]]] = None,
        global_default: str = "standard",
    ) -> None:
        global_default = str(global_default).lower()
        if global_default not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported global_default mode '{global_default}'")
        self.global_default: str = global_default
        self.mode_by_channel: Dict[str, str] = dict(mode_by_channel or {})
        self._mode_lookup: Dict[str, str] = _normalize_mapping(mode_by_channel)
        if "default" in self._mode_lookup:
            self.global_default = self._mode_lookup["default"]
        self.clip: Dict[str, Tuple[float, float]] = dict(clip or {})
        self._clip_lookup: Dict[str, Tuple[float, float]] = _normalize_clip(clip)
        self.stats: Dict[str, Dict[str, Any]] = {}

    def _resolve_mode(self, channel: str) -> str:
        key = str(channel)
        lowered = key.lower()
        prefix = lowered.split("_", 1)[0]
        for candidate in (lowered, prefix, "default"):
            if candidate in self._mode_lookup:
                mode = self._mode_lookup[candidate]
                break
        else:
            mode = self.global_default
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode '{mode}' for channel '{channel}'")
        return mode

    def _resolve_clip(self, channel: str) -> Optional[Tuple[float, float]]:
        key = str(channel)
        lowered = key.lower()
        prefix = lowered.split("_", 1)[0]
        for candidate in (lowered, prefix, "default"):
            if candidate in self._clip_lookup:
                return self._clip_lookup[candidate]
        return None

    def _ensure_stats(self, channel: str, mode: str) -> Dict[str, Any]:
        stats = self.stats.get(channel)
        if stats is not None:
            if stats.get("mode") != mode:
                raise ValueError(
                    f"Inconsistent mode for channel '{channel}': {stats.get('mode')} vs {mode}"
                )
            return stats

        stats = {"mode": mode, "eps": EPS_DEFAULT}
        if mode == "standard":
            stats.update({"count": 0, "mean": 0.0, "M2": 0.0})
        elif mode == "minmax":
            stats.update({"min": None, "max": None})
        elif mode == "robust":
            stats.update({"median": None, "mad": None})
        self.stats[channel] = stats
        return stats

    def _validate_data_meta(
        self, data: np.ndarray, meta: Dict[str, Any]
    ) -> Tuple[np.ndarray, Sequence[str]]:
        if "channels" not in meta:
            raise ValueError("meta must contain 'channels'")
        channels = list(meta["channels"])
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"data must be 2D (C,T), got ndim={arr.ndim}")
        if arr.shape[0] != len(channels):
            raise ValueError(
                f"data channel dimension mismatch: {arr.shape[0]} vs {len(channels)} channels"
            )
        return arr, channels

    def partial_fit(self, data: np.ndarray, meta: Dict[str, Any]) -> None:
        """
        Update scaler statistics with a single window.

        Notes:
            - Robust statistics are not updated during partial_fit; call fit() to recompute.
        """
        arr, channels = self._validate_data_meta(data, meta)
        for idx, channel in enumerate(channels):
            mode = self._resolve_mode(channel)
            stats = self._ensure_stats(channel, mode)
            values = arr[idx]
            valid = values[~np.isnan(values)]
            if mode == "standard":
                _update_standard_online(stats, valid)
            elif mode == "minmax":
                _update_minmax(stats, valid)
            elif mode == "robust":
                stats.setdefault("median", stats.get("median"))
                stats.setdefault("mad", stats.get("mad"))

    def fit(
        self, windows_iter: Iterable[Window], max_windows: Optional[int] = None
    ) -> None:
        """Learn statistics from an iterable of windows."""
        if max_windows is not None and max_windows <= 0:
            return

        robust_samples: Dict[str, np.ndarray] = {}
        processed = 0
        for data, meta in windows_iter:
            if max_windows is not None and processed >= max_windows:
                break
            arr, channels = self._validate_data_meta(data, meta)
            self.partial_fit(arr, meta)
            for idx, channel in enumerate(channels):
                mode = self._resolve_mode(channel)
                if mode != "robust":
                    continue
                values = arr[idx]
                valid = values[~np.isnan(values)]
                if valid.size:
                    bucket = robust_samples.get(channel)
                    if bucket is None:
                        robust_samples[channel] = np.array(
                            valid, dtype=np.float64, copy=True
                        )
                    else:
                        combined = np.concatenate(
                            (bucket, np.array(valid, dtype=np.float64, copy=True)),
                            axis=0,
                        )
                        if combined.size > ROBUST_MAX_SAMPLES_PER_CHANNEL:
                            combined = combined[-ROBUST_MAX_SAMPLES_PER_CHANNEL:]
                        robust_samples[channel] = combined
            processed += 1

        for channel, samples in robust_samples.items():
            if samples.size == 0:
                continue
            median = float(np.nanmedian(samples))
            mad = float(np.nanmedian(np.abs(samples - median)))
            stats = self._ensure_stats(channel, "robust")
            stats["median"] = median
            stats["mad"] = max(mad, stats.get("eps", EPS_DEFAULT))

    def transform(self, data: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
        """Scale window data per channel using learned statistics (float32 output)."""
        arr, channels = self._validate_data_meta(data, meta)
        result = np.array(arr, dtype=np.float32, copy=True)
        for idx, channel in enumerate(channels):
            mode = self._resolve_mode(channel)
            values = result[idx]
            mask = np.isnan(values)
            valid_idx = ~mask
            if not np.any(valid_idx):
                clip_range = self._resolve_clip(channel)
                if clip_range is not None:
                    np.clip(values, clip_range[0], clip_range[1], out=values)
                continue
            if mode == "none":
                clip_range = self._resolve_clip(channel)
                if clip_range is not None:
                    np.clip(values, clip_range[0], clip_range[1], out=values)
                continue

            stats = self.stats.get(channel)
            if stats is None:
                raise RuntimeError(
                    f"No statistics for channel '{channel}' (expected mode='{mode}'). Call fit/partial_fit first."
                )

            if mode == "standard":
                count = stats.get("count", 0)
                if count == 0:
                    raise RuntimeError(
                        f"Standard scaler statistics missing for channel '{channel}'"
                    )
                variance = 0.0
                if count > 1:
                    variance = stats.get("M2", 0.0) / (count - 1)
                std = float(np.sqrt(max(variance, 0.0)))
                std = max(std, stats.get("eps", EPS_DEFAULT))
                centered = values[valid_idx].astype(np.float64, copy=False) - stats.get(
                    "mean", 0.0
                )
                values[valid_idx] = (centered / std).astype(np.float32, copy=False)
            elif mode == "minmax":
                min_val = stats.get("min")
                max_val = stats.get("max")
                if min_val is None or max_val is None:
                    raise RuntimeError(
                        f"MinMax statistics missing for channel '{channel}'"
                    )
                scale = max(max_val - min_val, stats.get("eps", EPS_DEFAULT))
                inv_scale = _safe_div(1.0, scale, stats.get("eps", EPS_DEFAULT))
                centered = values[valid_idx].astype(np.float64, copy=False) - min_val
                values[valid_idx] = (centered * inv_scale).astype(
                    np.float32, copy=False
                )
            elif mode == "robust":
                median = stats.get("median")
                mad = stats.get("mad")
                if median is None or mad is None:
                    raise RuntimeError(
                        f"Robust statistics missing for channel '{channel}'"
                    )
                scale = max(mad, stats.get("eps", EPS_DEFAULT)) * ROBUST_SCALE
                centered = values[valid_idx].astype(np.float64, copy=False) - median
                values[valid_idx] = (centered / scale).astype(np.float32, copy=False)

            clip_range = self._resolve_clip(channel)
            if clip_range is not None:
                np.clip(values, clip_range[0], clip_range[1], out=values)

        return result

    def inverse_transform(self, data: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
        """Reverse scaling operation for supported modes."""
        arr, channels = self._validate_data_meta(data, meta)
        result = np.array(arr, dtype=np.float32, copy=True)
        for idx, channel in enumerate(channels):
            mode = self._resolve_mode(channel)
            values = result[idx]
            mask = np.isnan(values)
            valid_idx = ~mask
            if not np.any(valid_idx):
                continue
            if mode == "none":
                continue

            stats = self.stats.get(channel)
            if stats is None:
                raise RuntimeError(
                    f"No statistics for channel '{channel}' (expected mode='{mode}'). Call fit/partial_fit first."
                )

            if mode == "standard":
                count = stats.get("count", 0)
                if count == 0:
                    raise RuntimeError(
                        f"Standard scaler statistics missing for channel '{channel}'"
                    )
                variance = 0.0
                if count > 1:
                    variance = stats.get("M2", 0.0) / (count - 1)
                std = float(np.sqrt(max(variance, 0.0)))
                std = max(std, stats.get("eps", EPS_DEFAULT))
                values[valid_idx] = (
                    values[valid_idx] * std + stats.get("mean", 0.0)
                ).astype(np.float32, copy=False)
            elif mode == "minmax":
                min_val = stats.get("min")
                max_val = stats.get("max")
                if min_val is None or max_val is None:
                    raise RuntimeError(
                        f"MinMax statistics missing for channel '{channel}'"
                    )
                scale = max(max_val - min_val, stats.get("eps", EPS_DEFAULT))
                values[valid_idx] = (values[valid_idx] * scale + min_val).astype(
                    np.float32, copy=False
                )
            elif mode == "robust":
                median = stats.get("median")
                mad = stats.get("mad")
                if median is None or mad is None:
                    raise RuntimeError(
                        f"Robust statistics missing for channel '{channel}'"
                    )
                scale = max(mad, stats.get("eps", EPS_DEFAULT)) * ROBUST_SCALE
                values[valid_idx] = (values[valid_idx] * scale + median).astype(
                    np.float32, copy=False
                )

        return result

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "version": "scaler.v1",
            "global_default": self.global_default,
            "mode_by_channel": dict(self.mode_by_channel),
            "clip": {k: list(v) for k, v in self.clip.items()},
            "stats": {},
        }
        for channel, stats in self.stats.items():
            serialised: Dict[str, Any] = {
                "mode": stats.get("mode"),
                "eps": float(stats.get("eps", EPS_DEFAULT)),
            }
            mode = stats.get("mode")
            if mode == "standard":
                serialised.update(
                    {
                        "count": int(stats.get("count", 0)),
                        "mean": float(stats.get("mean", 0.0)),
                        "M2": float(stats.get("M2", 0.0)),
                    }
                )
            elif mode == "minmax":
                serialised.update(
                    {
                        "min": (
                            None
                            if stats.get("min") is None
                            else float(stats.get("min"))
                        ),
                        "max": (
                            None
                            if stats.get("max") is None
                            else float(stats.get("max"))
                        ),
                    }
                )
            elif mode == "robust":
                serialised.update(
                    {
                        "median": (
                            None
                            if stats.get("median") is None
                            else float(stats.get("median"))
                        ),
                        "mad": (
                            None
                            if stats.get("mad") is None
                            else float(stats.get("mad"))
                        ),
                    }
                )
            payload["stats"][channel] = serialised
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "WindowScaler":
        if payload.get("version") != "scaler.v1":
            raise ValueError("Unsupported scaler payload version")
        scaler = cls(
            mode_by_channel=payload.get("mode_by_channel"),
            clip=payload.get("clip"),
            global_default=payload.get("global_default", "standard"),
        )
        stats_payload = payload.get("stats", {})
        for channel, info in stats_payload.items():
            mode = info.get("mode")
            if mode is None:
                continue
            stats = {
                "mode": mode,
                "eps": float(info.get("eps", EPS_DEFAULT)),
            }
            if mode == "standard":
                stats.update(
                    {
                        "count": int(info.get("count", 0)),
                        "mean": float(info.get("mean", 0.0)),
                        "M2": float(info.get("M2", 0.0)),
                    }
                )
            elif mode == "minmax":
                stats.update(
                    {
                        "min": None if info.get("min") is None else float(info["min"]),
                        "max": None if info.get("max") is None else float(info["max"]),
                    }
                )
            elif mode == "robust":
                stats.update(
                    {
                        "median": (
                            None
                            if info.get("median") is None
                            else float(info["median"])
                        ),
                        "mad": None if info.get("mad") is None else float(info["mad"]),
                    }
                )
            scaler.stats[channel] = stats
        return scaler

    def save(self, path: str) -> None:
        payload = self.to_dict()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(
                payload,
                handle,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )

    @classmethod
    def load(cls, path: str) -> "WindowScaler":
        target = Path(path)
        with target.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)
