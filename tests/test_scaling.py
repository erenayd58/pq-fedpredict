from __future__ import annotations

import numpy as np

from src.pipeline.scaling import WindowScaler


def test_scaler_roundtrip_smoke():
    channels = ["accel_x", "acoustic", "current", "temp"]
    data = np.vstack(
        [
            np.linspace(0, 1, 128),
            np.linspace(10, 20, 128),
            np.linspace(-5, 5, 128),
            np.linspace(100, 110, 128),
        ]
    ).astype(np.float32)
    meta = {"channels": channels}
    scaler = WindowScaler(
        mode_by_channel={
            "accel": "standard",
            "acoustic": "standard",
            "current": "minmax",
            "temp": "robust",
        }
    )
    scaler.partial_fit(data, meta)
    scaler.fit([(data, meta)], max_windows=1)

    X = scaler.transform(data, meta)
    assert X.dtype == np.float32
    assert np.all(np.isfinite(X))

    X_inv = scaler.inverse_transform(X, meta)
    assert np.allclose(X_inv, data, atol=1.0)
