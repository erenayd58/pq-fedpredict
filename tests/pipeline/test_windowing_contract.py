"""
Windowing vs data-contract checks.

Skip clearly if Eren's windowing code is not yet integrated in Sprint-2.
"""

import pytest

try:
    from src.data import pipeline
    from src.utils.config_loader import load_cfg
except ImportError:
    pytest.skip(
        "Eren windowing pipeline not implemented yet " "(imports missing in Sprint-2).",
        allow_module_level=True,
    )


if not hasattr(pipeline, "to_windows"):
    pytest.skip(
        "Eren windowing pipeline not implemented yet "
        "(no windowing function found in Sprint-2).",
        allow_module_level=True,
    )


def test_windowing_config_contract():
    cfg = load_cfg()
    data_cfg = cfg.data

    window_size = data_cfg.get("window_size")
    stride = data_cfg.get("stride")
    fs_hz = data_cfg.get("sampling_hz") or data_cfg.get("fs_hz") or data_cfg.get("fs")
    channels = data_cfg.get("channels")

    assert isinstance(window_size, int) and isinstance(
        stride, int
    ), "window_size and stride must be integers"
    assert (
        window_size > stride
    ), "window_size must be strictly greater than stride to enforce overlap"

    assert fs_hz is not None and fs_hz > 0, "sampling frequency must be positive"

    assert (
        isinstance(channels, (list, tuple)) and len(channels) > 0
    ), "channels must be a non-empty list"
    assert all(
        isinstance(ch, str) and ch for ch in channels
    ), "channels entries must be non-empty strings"
