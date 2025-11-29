from __future__ import annotations

import numpy as np
from numpy.random import Generator

from .utils import MachineState, resolve_rng


def _integrate_phase(freq: np.ndarray, dt: np.ndarray) -> np.ndarray:
    return 2.0 * np.pi * np.cumsum(freq * dt)


def gen_vibration(
    state: MachineState,
    *,
    axis_gain: float = 1.0,
    noise_std: float = 0.02,
    harmonics: tuple[int, ...] = (1, 2, 3),
    seed: int | None = None,
    rng: Generator | None = None,
) -> np.ndarray:
    """Generate vibration signal correlated with machine load and failures."""
    rng = resolve_rng(seed, rng)
    t = state.t
    if t.size == 0:
        return np.array([], dtype=np.float32)

    base_freq = state.rpm / 60.0
    phase = _integrate_phase(base_freq, state.dt)
    base_amp = axis_gain * (0.08 + 0.5 * state.load + 0.35 * state.failure_progress)
    base_amp *= 1.0 + 0.5 * state.overlays.vibration_gain

    signal = np.zeros_like(t, dtype=np.float64)
    phase_offsets = rng.uniform(0.0, 2.0 * np.pi, size=len(harmonics))
    for idx, harm in enumerate(harmonics):
        amp = base_amp / ((idx + 1) ** 1.2)
        signal += amp * np.sin(harm * phase + phase_offsets[idx])

    if np.any(state.overlays.vibration_outer):
        outer_phase = _integrate_phase(base_freq * 3.1, state.dt)
        signal += (
            0.6 * axis_gain * state.overlays.vibration_outer * np.sin(outer_phase + 0.4)
        )

    if np.any(state.overlays.vibration_inner):
        inner_phase = _integrate_phase(base_freq * 4.2, state.dt)
        signal += (
            0.55
            * axis_gain
            * state.overlays.vibration_inner
            * np.sin(inner_phase - 0.3)
        )

    signal += axis_gain * state.overlays.vibration_impulse

    broadband = rng.normal(
        0.0,
        noise_std * (1.0 + 0.4 * state.load + 0.3 * state.overlays.acoustic_gain),
        size=t.shape,
    )
    signal += broadband

    return signal.astype(np.float32, copy=False)
