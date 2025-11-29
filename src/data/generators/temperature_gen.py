from __future__ import annotations

import numpy as np
from numpy.random import Generator

from .utils import MachineState, resolve_rng


def gen_temperature(
    state: MachineState,
    *,
    current_rms: np.ndarray,
    ambient: float = 24.0,
    base_tau: float = 240.0,
    heating_gain: float = 0.004,
    cooling_gain: float = 0.003,
    noise_std: float = 0.08,
    seed: int | None = None,
    rng: Generator | None = None,
) -> np.ndarray:
    """
    Generate temperature with thermal inertia driven by electrical load.
    """
    rng = resolve_rng(seed, rng)
    n_samples = state.t.size
    if n_samples == 0:
        return np.array([], dtype=np.float32)

    if current_rms.shape != state.t.shape:
        raise ValueError("current_rms must be aligned with machine state timeline.")

    temp = np.empty(n_samples, dtype=np.float64)
    temp[0] = ambient + 2.0 * state.load[0]

    for idx in range(1, n_samples):
        dt = max(state.dt[idx], 1e-6)
        effective_tau = base_tau / (1.0 + 3.5 * state.overlays.cooling_loss[idx])
        effective_tau = max(effective_tau, 25.0)

        heating = heating_gain * (current_rms[idx] ** 2)
        heating += 0.002 * state.load[idx]
        heating += 0.01 * state.overlays.temperature_forcing[idx]

        cooling = cooling_gain * (1.0 - state.overlays.cooling_loss[idx])
        cooling_term = cooling * max(temp[idx - 1] - ambient, 0.0)

        delta = dt * ((heating * effective_tau) - cooling_term)
        temp[idx] = temp[idx - 1] + delta

    noise = rng.normal(0.0, noise_std, size=n_samples)
    temp += noise
    temp = np.clip(temp, ambient - 5.0, ambient + 120.0)
    return temp.astype(np.float32, copy=False)
