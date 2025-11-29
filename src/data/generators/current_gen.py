from __future__ import annotations

import numpy as np
from numpy.random import Generator

from .utils import MachineState, resolve_rng


def gen_current(
    state: MachineState,
    *,
    mains_hz: float = 50.0,
    noise_std: float = 0.05,
    harmonics: tuple[int, ...] = (1, 3, 5),
    seed: int | None = None,
    rng: Generator | None = None,
) -> np.ndarray:
    """Generate three-phase current magnitude coupled to machine state."""
    rng = resolve_rng(seed, rng)
    t = state.t
    load = state.load
    overlays = state.overlays

    dc = 2.0 + 18.0 * load
    dc += 1.0 * overlays.current_bias
    dc += 0.5 * state.failure_progress
    dc += 0.3 * overlays.temperature_forcing

    ripple_scale = 0.55 * (0.4 + load) * (1.0 + 0.25 * state.failure_progress)
    ripple_scale += 0.12 * overlays.current_bias
    ripple_scale += 0.05 * overlays.vibration_gain

    signal = np.full_like(t, dc, dtype=np.float64)
    for idx, harm in enumerate(harmonics, start=1):
        amp = ripple_scale / (idx + 0.35)
        signal += amp * np.sin(2.0 * np.pi * mains_hz * harm * t + 0.2 * idx)

    signal += overlays.current_spike

    noise_scale = noise_std * (0.35 + 0.2 * load + 0.1 * overlays.acoustic_gain)
    noise = rng.normal(0.0, noise_scale, size=t.shape)
    signal += noise
    signal = np.clip(signal, -30.0, 30.0)

    return signal.astype(np.float32, copy=False)
