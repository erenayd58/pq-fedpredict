from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np
from numpy.random import Generator

from .failure_models import (
    FAILURE_LABELS,
    FAILURE_TO_INDEX,
    OPERATING_MODES,
    OPERATING_TO_INDEX,
    FailureOverlays,
    build_failure_overlays,
)


def make_time(fs: float, sec: float) -> np.ndarray:
    """Return a regularly sampled time vector in seconds."""
    n_samples = int(round(fs * sec))
    return np.linspace(0.0, sec, n_samples, endpoint=False, dtype=np.float64)


def resolve_rng(seed: int | None, rng: Generator | None) -> Generator:
    """Return a numpy Generator, enforcing mutually exclusive seed/rng usage."""
    if seed is not None and rng is not None:
        raise ValueError("Provide either seed or rng, not both.")
    return rng or np.random.default_rng(seed)


def _seconds_to_samples(seconds: float, fs: float) -> int:
    return max(int(round(seconds * fs)), 1)


def _smooth(series: np.ndarray, window: int) -> np.ndarray:
    if series.size == 0:
        return series
    window = max(1, min(window, series.size))
    if window == 1:
        return series
    kernel = np.ones(window, dtype=np.float64)
    kernel /= kernel.sum()
    return np.convolve(series, kernel, mode="same")


@dataclass(slots=True)
class MachineState:
    t: np.ndarray
    dt: np.ndarray
    fs: float
    rpm: np.ndarray
    load: np.ndarray
    operating_mode: np.ndarray  # int indices -> OPERATING_MODES
    failure_mode: np.ndarray  # int indices -> FAILURE_LABELS
    time_since_failure_start: np.ndarray
    failure_progress: np.ndarray
    overlays: FailureOverlays
    metadata: Dict[str, float] = field(default_factory=dict)

    def operating_mode_names(self) -> np.ndarray:
        return np.array(
            [OPERATING_MODES[idx] for idx in self.operating_mode], dtype=object
        )

    def failure_mode_names(self) -> np.ndarray:
        return np.array(
            [FAILURE_LABELS[idx] for idx in self.failure_mode], dtype=object
        )

    def mask(self, label: str) -> np.ndarray:
        label = label.lower()
        if label == "healthy":
            return (self.failure_mode == FAILURE_TO_INDEX["healthy"]).astype(np.float64)
        key = label.upper()
        idx = FAILURE_TO_INDEX.get(key)
        if idx is None:
            return np.zeros_like(self.t, dtype=np.float64)
        return (self.failure_mode == idx).astype(np.float64)

    def resample(self, target_t: np.ndarray) -> "MachineState":
        target_t = np.asarray(target_t, dtype=np.float64)
        if target_t.ndim != 1:
            raise ValueError("target_t must be one-dimensional.")
        if target_t.size == 0:
            return MachineState(
                t=target_t,
                dt=np.zeros(0, dtype=np.float64),
                fs=self.fs,
                rpm=np.zeros(0, dtype=np.float64),
                load=np.zeros(0, dtype=np.float64),
                operating_mode=np.zeros(0, dtype=int),
                failure_mode=np.zeros(0, dtype=int),
                time_since_failure_start=np.zeros(0, dtype=np.float64),
                failure_progress=np.zeros(0, dtype=np.float64),
                overlays=self.overlays.resample(self.t, target_t),
                metadata=self.metadata.copy(),
            )

        def interp_linear(arr: np.ndarray) -> np.ndarray:
            return np.interp(target_t, self.t, arr)

        def interp_nearest(arr: np.ndarray) -> np.ndarray:
            idx = np.interp(target_t, self.t, np.arange(self.t.size))
            idx = np.clip(np.round(idx).astype(int), 0, self.t.size - 1)
            return arr[idx]

        dt = np.zeros_like(target_t, dtype=np.float64)
        if target_t.size > 1:
            dt[1:] = np.diff(target_t)
        fs_est = (
            1.0 / np.mean(dt[1:])
            if target_t.size > 1 and np.mean(dt[1:]) > 0
            else self.fs
        )

        return MachineState(
            t=target_t,
            dt=dt,
            fs=fs_est,
            rpm=interp_linear(self.rpm),
            load=interp_linear(self.load),
            operating_mode=interp_nearest(self.operating_mode).astype(int),
            failure_mode=interp_nearest(self.failure_mode).astype(int),
            time_since_failure_start=interp_linear(self.time_since_failure_start),
            failure_progress=interp_linear(self.failure_progress),
            overlays=self.overlays.resample(self.t, target_t),
            metadata=self.metadata.copy(),
        )

    def snapshot(self, idx: int) -> Dict[str, float | str]:
        idx = int(idx)
        if idx < 0 or idx >= self.t.size:
            raise IndexError("MachineState snapshot index out of range.")
        return {
            "t": float(self.t[idx]),
            "rpm": float(self.rpm[idx]),
            "load": float(self.load[idx]),
            "operating_mode": OPERATING_MODES[self.operating_mode[idx]],
            "failure_mode": FAILURE_LABELS[self.failure_mode[idx]],
            "time_since_failure_start": float(self.time_since_failure_start[idx]),
        }


# Base probability distribution for first 4 operating modes
_BASE_PROBS = np.array([0.25, 0.45, 0.15, 0.15], dtype=float)


def _get_operating_mode_probs() -> np.ndarray:
    """
    Generate probability distribution for OPERATING_MODES.

    Handles variable number of modes by:
    - Using base probabilities for first 4 modes (idle, cutting, rapid, finishing)
    - Distributing remaining probability equally among extra modes (e.g., tool_change)
    """
    n_modes = len(OPERATING_MODES)
    if n_modes <= len(_BASE_PROBS):
        # Use only the first n probabilities
        probs = _BASE_PROBS[:n_modes]
    else:
        # Distribute remaining probability among extra modes
        remaining = 1.0 - _BASE_PROBS.sum()
        extra = max(remaining, 0.0)
        n_extra = n_modes - len(_BASE_PROBS)
        tail = np.full(n_extra, extra / n_extra)
        probs = np.concatenate([_BASE_PROBS, tail])

    # Normalize for numerical safety
    probs = probs / probs.sum()
    return probs


def _generate_operating_modes(
    n_samples: int,
    fs: float,
    rng: Generator,
) -> np.ndarray:
    modes = np.zeros(n_samples, dtype=int)
    min_len = _seconds_to_samples(1.5, fs)
    max_len = _seconds_to_samples(4.5, fs)
    probs = _get_operating_mode_probs()
    cursor = 0
    while cursor < n_samples:
        seg_len = int(rng.integers(min_len, max_len + 1))
        mode = rng.choice(len(OPERATING_MODES), p=probs)
        end = min(cursor + seg_len, n_samples)
        modes[cursor:end] = mode
        cursor = end
    return modes


def _base_load_profile(
    operating_mode: np.ndarray,
    base_load: float,
    rng: Generator,
) -> np.ndarray:
    n_samples = operating_mode.size
    base = np.zeros(n_samples, dtype=np.float64)
    noise_low = _smooth(rng.normal(0.0, 0.03, size=n_samples), 128)
    noise_fast = _smooth(rng.normal(0.0, 0.015, size=n_samples), 32)
    for mode_idx, mode in enumerate(OPERATING_MODES):
        mask = operating_mode == mode_idx
        if not np.any(mask):
            continue
        if mode == "idle":
            target = 0.05 + 0.03 * rng.random(mask.sum())
        elif mode == "cutting":
            target = base_load * (0.7 + 0.4 * rng.random(mask.sum()))
        elif mode == "rapid":
            target = 0.25 + 0.1 * rng.random(mask.sum())
        elif mode == "finishing":
            target = base_load * (0.45 + 0.25 * rng.random(mask.sum()))
        elif mode == "tool_change":
            target = 0.15 + 0.08 * rng.random(mask.sum())  # Low load during tool change
        else:
            # Fallback for any unknown modes
            target = base_load * 0.5
        base[mask] = target
    base += 0.12 * noise_low + 0.08 * noise_fast
    return np.clip(base, 0.02, 1.35)


def _base_rpm_profile(
    operating_mode: np.ndarray,
    base_rpm: float,
    rng: Generator,
) -> np.ndarray:
    n_samples = operating_mode.size
    rpm = np.zeros(n_samples, dtype=np.float64)
    slow = _smooth(rng.normal(0.0, 0.015, size=n_samples), 256)
    for mode_idx, mode in enumerate(OPERATING_MODES):
        mask = operating_mode == mode_idx
        if not np.any(mask):
            continue
        if mode == "idle":
            rpm[mask] = base_rpm * rng.uniform(0.05, 0.12)
        elif mode == "cutting":
            rpm[mask] = base_rpm * (0.95 + 0.08 * rng.normal(size=mask.sum()))
        elif mode == "rapid":
            rpm[mask] = base_rpm * (0.6 + 0.15 * rng.normal(size=mask.sum()))
        elif mode == "finishing":
            rpm[mask] = base_rpm * (0.8 + 0.06 * rng.normal(size=mask.sum()))
        elif mode == "tool_change":
            rpm[mask] = base_rpm * rng.uniform(
                0.02, 0.08
            )  # Very low RPM during tool change
        else:
            # Fallback for unknown modes
            rpm[mask] = base_rpm * 0.5
    rpm += base_rpm * 0.04 * slow
    return np.clip(rpm, 0.0, base_rpm * 1.25)


def _assign_failure_modes(
    t: np.ndarray,
    timeline: Sequence[tuple[float, float, str]] | None,
) -> np.ndarray:
    failure = np.full(t.shape, FAILURE_TO_INDEX["healthy"], dtype=int)
    if not timeline:
        return failure
    for start, end, label in timeline:
        if label not in FAILURE_TO_INDEX:
            continue
        idx = FAILURE_TO_INDEX[label]
        mask = (t >= start) & (t < end)
        failure[mask] = idx
    return failure


def _time_since_failure(t: np.ndarray, failure_mode: np.ndarray) -> np.ndarray:
    tsf = np.zeros_like(t, dtype=np.float64)
    current_start = None
    current_mode = FAILURE_TO_INDEX["healthy"]
    for idx, mode in enumerate(failure_mode):
        if mode == FAILURE_TO_INDEX["healthy"]:
            current_start = None
            current_mode = mode
            continue
        if current_start is None or mode != current_mode:
            current_start = t[idx]
            current_mode = mode
        tsf[idx] = t[idx] - (current_start if current_start is not None else t[idx])
    return tsf


def simulate_machine_state(
    t: np.ndarray,
    *,
    base_load: float,
    base_rpm: float,
    fault_timeline: Sequence[tuple[float, float, str]] | None = None,
    seed: int | None = None,
    rng: Generator | None = None,
) -> MachineState:
    rng = resolve_rng(seed, rng)
    t = np.asarray(t, dtype=np.float64)
    n_samples = t.size
    dt = np.zeros_like(t, dtype=np.float64)
    if n_samples > 1:
        dt[1:] = np.diff(t)
    avg_dt = np.mean(dt[1:]) if n_samples > 1 else 0.0
    if not np.isfinite(avg_dt) or avg_dt <= 0:
        avg_dt = 1.0
    fs = 1.0 / max(avg_dt, 1e-6)

    if n_samples == 0:
        overlays = FailureOverlays.zeros(0)
        return MachineState(
            t=t,
            dt=dt,
            fs=fs,
            rpm=np.zeros(0, dtype=np.float64),
            load=np.zeros(0, dtype=np.float64),
            operating_mode=np.zeros(0, dtype=int),
            failure_mode=np.zeros(0, dtype=int),
            time_since_failure_start=np.zeros(0, dtype=np.float64),
            failure_progress=np.zeros(0, dtype=np.float64),
            overlays=overlays,
            metadata={},
        )

    operating_mode = _generate_operating_modes(n_samples, fs, rng)
    load = _base_load_profile(operating_mode, base_load, rng)
    rpm = _base_rpm_profile(operating_mode, base_rpm, rng)

    failure_mode = _assign_failure_modes(t, fault_timeline)
    time_since_failure = _time_since_failure(t, failure_mode)
    failure_progress = np.clip(time_since_failure / 20.0, 0.0, 1.5)

    overlays = build_failure_overlays(
        failure_mode,
        t,
        time_since_failure,
        seed=rng.integers(0, 1_000_000),
    )

    metadata = {
        "base_load": float(base_load),
        "base_rpm": float(base_rpm),
    }

    return MachineState(
        t=t,
        dt=dt,
        fs=fs,
        rpm=rpm,
        load=load,
        operating_mode=operating_mode,
        failure_mode=failure_mode,
        time_since_failure_start=time_since_failure,
        failure_progress=failure_progress,
        overlays=overlays,
        metadata=metadata,
    )
