from __future__ import annotations

import numpy as np

from src.data.generators import (
    gen_acoustic,
    gen_current,
    gen_temperature,
    gen_vibration,
    make_time,
    simulate_machine_state,
)


def _sliding_rms(signal: np.ndarray, window: int) -> np.ndarray:
    window = max(int(window), 1)
    if window == 1:
        return np.abs(signal.astype(np.float64, copy=False))
    kernel = np.ones(window, dtype=np.float64) / window
    power = signal.astype(np.float64, copy=False) ** 2
    smoothed = np.convolve(power, kernel, mode="same")
    return np.sqrt(np.maximum(smoothed, 1e-12))


def test_correlated_generators_follow_machine_state():
    fs, sec = 6400, 2.0
    t = make_time(fs, sec)
    timeline = [(0.5, 1.6, "F5")]
    state = simulate_machine_state(
        t, base_load=0.7, base_rpm=1800.0, fault_timeline=timeline, seed=5
    )

    current_a = gen_current(state, seed=21)
    current_b = gen_current(state, seed=21)
    vibration = gen_vibration(state, seed=22)
    acoustic = gen_acoustic(state, seed=23)

    window = max(int(fs * 0.15), 8)
    current_rms = _sliding_rms(current_a, window)
    temperature = gen_temperature(state, current_rms=current_rms, seed=24)

    for sig in (current_a, vibration, acoustic, temperature):
        assert sig.dtype == np.float32
        assert sig.shape == t.shape
    assert np.allclose(current_a, current_b)

    corr = np.corrcoef(state.load, current_a.astype(np.float64))[0, 1]
    assert corr > 0.55


def test_tool_breakage_creates_impulsive_spikes():
    fs, sec = 6400, 1.5
    t = make_time(fs, sec)
    timeline = [(0.6, 1.1, "F3")]
    state = simulate_machine_state(
        t, base_load=0.8, base_rpm=2000.0, fault_timeline=timeline, seed=12
    )
    vibration = gen_vibration(state, seed=33)
    acoustic = gen_acoustic(state, seed=34)

    event_idx = int(np.argmax(state.overlays.vibration_impulse))
    assert state.overlays.vibration_impulse[event_idx] > 0.0

    span = max(int(0.15 * fs), 1)
    pre_slice = slice(max(event_idx - span, 0), max(event_idx - 1, 1))
    post_slice = slice(event_idx, min(event_idx + span, vibration.size))

    pre_vib_rms = float(np.sqrt(np.mean(vibration[pre_slice] ** 2)))
    post_vib_rms = float(np.sqrt(np.mean(vibration[post_slice] ** 2)))
    pre_acoustic_peak = float(np.max(np.abs(acoustic[pre_slice])))
    post_acoustic_peak = float(np.max(np.abs(acoustic[post_slice])))

    assert post_vib_rms > pre_vib_rms * 1.4
    assert post_acoustic_peak > pre_acoustic_peak * 2.2


def test_coolant_failure_drives_temperature_rise():
    fs, sec = 3200, 5.0
    t = make_time(fs, sec)
    timeline = [(1.0, 4.0, "F6")]
    state = simulate_machine_state(
        t, base_load=0.6, base_rpm=2200.0, fault_timeline=timeline, seed=19
    )
    current = gen_current(state, seed=45)
    window = max(int(fs * 0.2), 8)
    current_rms = _sliding_rms(current, window)
    temperature = gen_temperature(state, current_rms=current_rms, seed=44)

    high_mask = state.overlays.cooling_loss > 0.3
    pre_mask = state.t < 0.6

    assert high_mask.any()
    assert pre_mask.any()

    mean_hot = float(np.mean(temperature[high_mask]))
    mean_cool = float(np.mean(temperature[pre_mask]))
    assert mean_hot > mean_cool + 3.5
