from __future__ import annotations

import numpy as np
from numpy.random import Generator

from .utils import MachineState, resolve_rng


def _integrate_phase(freq: np.ndarray, dt: np.ndarray) -> np.ndarray:
    return 2.0 * np.pi * np.cumsum(freq * dt)


def gen_acoustic(
    state: MachineState,
    *,
    teeth: int = 6,
    noise_std: float = 0.02,
    seed: int | None = None,
    rng: Generator | None = None,
) -> np.ndarray:
    """Generate acoustic emission correlated with machine and failure state."""
    rng = resolve_rng(seed, rng)
    t = state.t
    if t.size == 0:
        return np.array([], dtype=np.float32)

    teeth = max(teeth, 1)
    tooth_freq = state.rpm / 60.0 * teeth
    impact_phase = _integrate_phase(tooth_freq, state.dt)

    base_amp = 0.015 + 0.18 * state.load + 0.12 * state.failure_progress
    base_amp *= 1.0 + 0.6 * state.overlays.acoustic_gain

    signal = base_amp * np.sin(impact_phase)
    signal += 0.5 * base_amp * np.sin(2.0 * impact_phase + 0.25)

    tone_phase = _integrate_phase(np.maximum(tooth_freq * 3.5, 80.0), state.dt)
    signal += (
        0.03 * (1.0 + 0.5 * state.overlays.acoustic_tone) * np.sin(tone_phase - 0.4)
    )

    signal += state.overlays.acoustic_burst

    broadband = rng.normal(
        0.0,
        noise_std * (1.0 + 0.6 * state.load + 0.5 * state.overlays.cooling_loss),
        size=t.shape,
    )
    signal += broadband

    return signal.astype(np.float32, copy=False)
