from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from numpy.random import Generator

Timeline = List[Tuple[float, float, str]]

# 24-Fault Taxonomy (v2.2) - Organized by Subsystem
FAILURE_LABELS: Tuple[str, ...] = (
    "healthy",
    # SPINDLE (F1-F6)
    "F1",  # Bearing Outer Race Fault
    "F2",  # Bearing Inner Race Fault (CRITICAL)
    "F3",  # Spindle Imbalance
    "F4",  # Spindle Motor Overload
    "F5",  # Encoder Failure
    "F6",  # Belt/Coupling Wear
    # TOOL (F7-F10)
    "F7",  # Tool Breakage (CRITICAL)
    "F8",  # Tool Wear (Critical)
    "F9",  # Tool Holder Looseness
    "F10",  # ATC Jam
    # AXIS (F11-F16)
    "F11",  # X-Axis Servo Overload
    "F12",  # Y-Axis Servo Overload
    "F13",  # Z-Axis Servo Overload
    "F14",  # Ball Screw Wear
    "F15",  # Linear Guide Contamination
    "F16",  # Axis Position Error
    # COOLANT (F17-F19)
    "F17",  # Coolant Pump Failure
    "F18",  # Coolant Flow Blockage
    "F19",  # Coolant Contamination
    # HYDRAULIC (F20-F22)
    "F20",  # Hydraulic Pressure Drop
    "F21",  # Hydraulic Leak
    "F22",  # Hydraulic Valve Stuck
    # POWER (F23-F24)
    "F23",  # Power Supply Voltage Fluctuation
    "F24",  # Phase Imbalance / THD
)

FAILURE_TO_INDEX: Dict[str, int] = {
    label: idx for idx, label in enumerate(FAILURE_LABELS)
}

# Subsystem Hierarchy (for 3-head model architecture)
SUBSYSTEMS: Tuple[str, ...] = (
    "SPINDLE",
    "TOOL",
    "AXIS",
    "COOLANT",
    "HYDRAULIC",
    "POWER",
)

FAULT_TO_SUBSYSTEM: Dict[str, str] = {
    "F1": "SPINDLE",
    "F2": "SPINDLE",
    "F3": "SPINDLE",
    "F4": "SPINDLE",
    "F5": "SPINDLE",
    "F6": "SPINDLE",
    "F7": "TOOL",
    "F8": "TOOL",
    "F9": "TOOL",
    "F10": "TOOL",
    "F11": "AXIS",
    "F12": "AXIS",
    "F13": "AXIS",
    "F14": "AXIS",
    "F15": "AXIS",
    "F16": "AXIS",
    "F17": "COOLANT",
    "F18": "COOLANT",
    "F19": "COOLANT",
    "F20": "HYDRAULIC",
    "F21": "HYDRAULIC",
    "F22": "HYDRAULIC",
    "F23": "POWER",
    "F24": "POWER",
}

OPERATING_MODES: Tuple[str, ...] = (
    "idle",
    "cutting",
    "rapid",
    "finishing",
    "tool_change",
)
OPERATING_TO_INDEX: Dict[str, int] = {
    label: idx for idx, label in enumerate(OPERATING_MODES)
}


def _seconds_to_samples(seconds: float, fs: float) -> int:
    return max(int(round(seconds * fs)), 1)


def _find_segments(mask: np.ndarray) -> List[Tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks + 1, [idx.size]))
    return [
        (int(idx[s]), int(idx[e - 1] + 1)) for s, e in zip(starts, ends, strict=False)
    ]


def make_single_fault_timeline(
    duration: float,
    fault_label: str,
    *,
    warmup_pct: float = 0.12,
) -> Timeline:
    """Return a simple healthy→fault sequence dominated by a single failure mode."""
    fault_label = fault_label.upper()
    if fault_label not in FAILURE_TO_INDEX:
        raise ValueError(f"Unknown failure label '{fault_label}'.")
    duration = max(float(duration), 0.0)
    if duration == 0.0:
        return []
    warmup = min(duration * max(warmup_pct, 0.0), max(1.0, 0.05 * duration))
    segments: Timeline = []
    if warmup > 0.0:
        segments.append((0.0, min(warmup, duration), "healthy"))
    if warmup < duration:
        segments.append((warmup, duration, fault_label))
    return segments


def make_timeline(
    t: np.ndarray,
    fault_spans: Dict[str, float],
    seed: int | None = None,
    jitter_pct: float = 0.1,
    duration: float | None = None,
    *,
    min_block_seconds: float = 5.0,
) -> Timeline:
    """
    Construct a sequential fault timeline given span ratios.

    Ensures that each block respects a minimum physical duration.
    """
    if duration is None:
        if not len(t):
            return []
        if len(t) > 1:
            dt = (t[-1] - t[0]) / (len(t) - 1)
        else:
            dt = 0.0
        duration = float(t[-1] + (dt if dt else 0.0))
    if duration <= 0.0:
        return []
    total_time = duration
    total_ratio = sum(fault_spans.values())
    if total_ratio > 1.0:
        raise ValueError("fault_spans ratios must sum to <= 1.0")

    rng = np.random.default_rng(seed)
    timeline: Timeline = []
    labels = sorted(fault_spans.keys())

    healthy_lead = min(max(0.02 * total_time, 0.3), total_time * 0.25)
    healthy_tail = healthy_lead
    if healthy_lead + healthy_tail >= total_time:
        healthy_lead = total_time * 0.1
        healthy_tail = 0.0

    cursor = healthy_lead
    enforce_min = total_time >= len(labels) * min_block_seconds if labels else False
    for idx, label in enumerate(labels):
        available_time = max(total_time - healthy_tail - cursor, 0.0)
        if available_time <= 0.0:
            break
        ratio = max(fault_spans[label], 0.0)
        base_duration = ratio * total_time
        if base_duration <= 0.0:
            continue
        jitter = 1.0 + rng.uniform(-jitter_pct, jitter_pct)
        seg_duration = base_duration * jitter
        if enforce_min:
            seg_duration = max(seg_duration, min_block_seconds)
        remaining_time = available_time
        if idx == len(labels) - 1 or seg_duration > remaining_time:
            seg_duration = max(0.0, remaining_time)
        start = cursor
        end = min(total_time, start + seg_duration)
        if end > start:
            timeline.append((start, end, label))
        cursor = end
        if cursor >= total_time:
            break
    return timeline


def label_at_time(t_s: float, timeline: Sequence[Tuple[float, float, str]]) -> str:
    """Return failure label active at time t_s (seconds)."""
    for start, end, label in timeline:
        if start <= t_s < end:
            return label
    return "healthy"


@dataclass(slots=True)
class FailureOverlays:
    current_bias: np.ndarray
    current_spike: np.ndarray
    vibration_gain: np.ndarray
    vibration_outer: np.ndarray
    vibration_inner: np.ndarray
    vibration_impulse: np.ndarray
    acoustic_gain: np.ndarray
    acoustic_burst: np.ndarray
    acoustic_tone: np.ndarray
    temperature_forcing: np.ndarray
    cooling_loss: np.ndarray

    @classmethod
    def zeros(cls, n_samples: int) -> "FailureOverlays":
        zeros = np.zeros(n_samples, dtype=np.float64)
        return cls(
            current_bias=zeros.copy(),
            current_spike=zeros.copy(),
            vibration_gain=zeros.copy(),
            vibration_outer=zeros.copy(),
            vibration_inner=zeros.copy(),
            vibration_impulse=zeros.copy(),
            acoustic_gain=zeros.copy(),
            acoustic_burst=zeros.copy(),
            acoustic_tone=zeros.copy(),
            temperature_forcing=zeros.copy(),
            cooling_loss=zeros.copy(),
        )

    def resample(self, src_t: np.ndarray, target_t: np.ndarray) -> "FailureOverlays":
        def interp(arr: np.ndarray, *, kind: str = "linear") -> np.ndarray:
            if arr.size == 0:
                return arr
            if kind == "nearest":
                idx = np.interp(target_t, src_t, np.arange(src_t.size))
                idx = np.clip(np.round(idx).astype(int), 0, src_t.size - 1)
                return arr[idx]
            return np.interp(target_t, src_t, arr)

        return FailureOverlays(
            current_bias=interp(self.current_bias),
            current_spike=interp(self.current_spike),
            vibration_gain=interp(self.vibration_gain),
            vibration_outer=interp(self.vibration_outer),
            vibration_inner=interp(self.vibration_inner),
            vibration_impulse=interp(self.vibration_impulse),
            acoustic_gain=interp(self.acoustic_gain),
            acoustic_burst=interp(self.acoustic_burst),
            acoustic_tone=interp(self.acoustic_tone),
            temperature_forcing=interp(self.temperature_forcing),
            cooling_loss=interp(self.cooling_loss),
        )


def build_failure_overlays(
    failure_idx: np.ndarray,
    t: np.ndarray,
    time_since_failure: np.ndarray,
    *,
    seed: int | None = None,
    rng: Generator | None = None,
) -> FailureOverlays:
    """
    Generate per-sensor modifiers that encode causal fault behaviour.

    Supports 24-fault taxonomy (F1-F24) organized by subsystems:
    - SPINDLE (F1-F6): Bearing, imbalance, motor, encoder, belt
    - TOOL (F7-F10): Breakage, wear, looseness, ATC
    - AXIS (F11-F16): Servo overload, screw, guide, position
    - COOLANT (F17-F19): Pump, blockage, contamination
    - HYDRAULIC (F20-F22): Pressure, leak, valve
    - POWER (F23-F24): Voltage, THD
    """
    rng = rng or np.random.default_rng(seed)
    overlays = FailureOverlays.zeros(len(t))
    n_samples = t.size

    if n_samples == 0:
        return overlays

    time_norm = np.clip(time_since_failure / np.maximum(t[-1], 1e-6), 0.0, 1.0)
    progress = np.clip(time_since_failure / 30.0, 0.0, 1.0)

    # === SPINDLE FAULTS (F1-F6) ===

    # F1: Bearing Outer Race Fault
    f1_mask = failure_idx == FAILURE_TO_INDEX["F1"]
    overlays.vibration_outer += f1_mask * (0.4 + 0.6 * progress)
    overlays.acoustic_tone += f1_mask * (0.2 + 0.3 * progress)
    overlays.current_bias += f1_mask * 0.05
    overlays.temperature_forcing += f1_mask * 0.03 * progress

    # F2: Bearing Inner Race Fault (CRITICAL)
    f2_mask = failure_idx == FAILURE_TO_INDEX["F2"]
    overlays.vibration_inner += f2_mask * (0.35 + 0.65 * progress)
    overlays.acoustic_tone += f2_mask * (0.15 + 0.35 * progress)
    overlays.current_bias += f2_mask * 0.06
    overlays.temperature_forcing += f2_mask * 0.04 * progress

    # F3: Spindle Imbalance
    f3_mask = failure_idx == FAILURE_TO_INDEX["F3"]
    overlays.vibration_gain += f3_mask * (0.3 + 0.4 * progress)
    overlays.acoustic_gain += f3_mask * (0.2 + 0.3 * progress)
    overlays.current_bias += f3_mask * 0.05

    # F4: Spindle Motor Overload
    f4_mask = failure_idx == FAILURE_TO_INDEX["F4"]
    overlays.current_bias += f4_mask * (0.8 + 0.6 * time_norm)
    overlays.vibration_gain += f4_mask * 0.4
    overlays.acoustic_gain += f4_mask * 0.35
    overlays.temperature_forcing += f4_mask * (0.8 + 0.7 * progress)

    # F5: Encoder Failure
    f5_mask = failure_idx == FAILURE_TO_INDEX["F5"]
    overlays.vibration_gain += f5_mask * 0.15  # Slight jitter
    overlays.current_spike += f5_mask * 0.2  # Position error compensation

    # F6: Belt/Coupling Wear
    f6_mask = failure_idx == FAILURE_TO_INDEX["F6"]
    overlays.vibration_gain += f6_mask * (0.25 + 0.35 * progress)
    overlays.acoustic_gain += f6_mask * (0.15 + 0.25 * progress)
    overlays.current_bias += f6_mask * 0.04

    # === TOOL FAULTS (F7-F10) ===

    # F7: Tool Breakage (CRITICAL - sudden event)
    if np.any(failure_idx == FAILURE_TO_INDEX["F7"]):
        f7_segments = _find_segments(failure_idx == FAILURE_TO_INDEX["F7"])
        fs_est = (n_samples - 1) / max(t[-1], 1e-6) if n_samples > 1 else 1.0
        for start_idx, end_idx in f7_segments:
            if end_idx - start_idx <= 1:
                continue
            event_idx = int(rng.integers(start_idx, min(start_idx + 10, end_idx)))
            window = _seconds_to_samples(0.5, fs=fs_est)
            window = max(window, 32)
            burst_len = min(window, n_samples - event_idx)
            envelope = np.exp(-np.linspace(0.0, 5.0, burst_len))
            overlays.vibration_impulse[event_idx : event_idx + burst_len] += (
                4.0 * envelope
            )
            overlays.acoustic_burst[event_idx : event_idx + burst_len] += 5.5 * envelope
            overlays.current_spike[event_idx:] += 3.5 * np.exp(
                -np.linspace(0.0, 4.0, n_samples - event_idx)
            )

    # F8: Tool Wear (Critical)
    f8_mask = failure_idx == FAILURE_TO_INDEX["F8"]
    overlays.acoustic_gain += f8_mask * (0.3 + 0.5 * progress)
    overlays.current_bias += f8_mask * (0.2 + 0.4 * progress)
    overlays.temperature_forcing += f8_mask * (0.3 + 0.5 * progress)

    # F9: Tool Holder Looseness (chatter)
    f9_mask = failure_idx == FAILURE_TO_INDEX["F9"]
    overlays.vibration_gain += f9_mask * (0.4 + 0.5 * progress)
    overlays.acoustic_tone += f9_mask * (0.3 + 0.4 * progress)

    # F10: ATC Jam
    f10_mask = failure_idx == FAILURE_TO_INDEX["F10"]
    overlays.current_spike += f10_mask * 0.6
    overlays.vibration_impulse += f10_mask * 0.4

    # === AXIS FAULTS (F11-F16) ===

    # F11-F13: X/Y/Z-Axis Servo Overload
    for axis_fault in ["F11", "F12", "F13"]:
        axis_mask = failure_idx == FAILURE_TO_INDEX[axis_fault]
        overlays.current_bias += axis_mask * (0.6 + 0.5 * progress)
        overlays.temperature_forcing += axis_mask * (0.4 + 0.5 * progress)
        overlays.vibration_gain += axis_mask * 0.2

    # F14: Ball Screw Wear
    f14_mask = failure_idx == FAILURE_TO_INDEX["F14"]
    overlays.vibration_gain += f14_mask * (0.25 + 0.40 * progress)
    overlays.acoustic_gain += f14_mask * (0.15 + 0.25 * progress)

    # F15: Linear Guide Contamination
    f15_mask = failure_idx == FAILURE_TO_INDEX["F15"]
    overlays.current_bias += f15_mask * (0.15 + 0.25 * progress)
    overlays.vibration_gain += f15_mask * 0.2

    # F16: Axis Position Error
    f16_mask = failure_idx == FAILURE_TO_INDEX["F16"]
    overlays.vibration_gain += f16_mask * 0.15
    overlays.current_spike += f16_mask * 0.25

    # === COOLANT FAULTS (F17-F19) ===

    # F17: Coolant Pump Failure
    f17_mask = failure_idx == FAILURE_TO_INDEX["F17"]
    overlays.temperature_forcing += f17_mask * (1.5 + 2.0 * progress)
    overlays.cooling_loss += f17_mask * (0.7 + 0.25 * progress)
    overlays.acoustic_gain += f17_mask * 0.3

    # F18: Coolant Flow Blockage
    f18_mask = failure_idx == FAILURE_TO_INDEX["F18"]
    overlays.temperature_forcing += f18_mask * (0.8 + 1.2 * progress)
    overlays.cooling_loss += f18_mask * (0.4 + 0.3 * progress)

    # F19: Coolant Contamination
    f19_mask = failure_idx == FAILURE_TO_INDEX["F19"]
    overlays.temperature_forcing += f19_mask * (0.5 + 0.8 * progress)
    overlays.acoustic_gain += f19_mask * 0.2

    # === HYDRAULIC FAULTS (F20-F22) ===

    # F20: Hydraulic Pressure Drop
    f20_mask = failure_idx == FAILURE_TO_INDEX["F20"]
    overlays.current_spike += f20_mask * 0.4
    overlays.vibration_gain += f20_mask * 0.25

    # F21: Hydraulic Leak
    f21_mask = failure_idx == FAILURE_TO_INDEX["F21"]
    overlays.acoustic_gain += f21_mask * (0.2 + 0.3 * progress)
    overlays.vibration_gain += f21_mask * 0.15

    # F22: Hydraulic Valve Stuck
    f22_mask = failure_idx == FAILURE_TO_INDEX["F22"]
    overlays.current_spike += f22_mask * 0.5
    overlays.acoustic_burst += f22_mask * 0.3

    # === POWER FAULTS (F23-F24) ===

    # F23: Power Supply Voltage Fluctuation
    f23_mask = failure_idx == FAILURE_TO_INDEX["F23"]
    overlays.current_spike += f23_mask * (0.3 + 0.4 * time_norm)
    overlays.vibration_gain += f23_mask * 0.2

    # F24: Phase Imbalance / THD
    f24_mask = failure_idx == FAILURE_TO_INDEX["F24"]
    overlays.current_bias += f24_mask * (0.25 + 0.35 * progress)
    overlays.vibration_gain += f24_mask * 0.15
    overlays.acoustic_gain += f24_mask * 0.1

    # Clip values to physical limits
    overlays.cooling_loss = np.clip(overlays.cooling_loss, 0.0, 0.95)
    overlays.temperature_forcing = np.clip(overlays.temperature_forcing, 0.0, None)
    overlays.current_bias = np.clip(overlays.current_bias, 0.0, None)

    return overlays
