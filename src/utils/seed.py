"""
Reproducibility utilities for PQ-FedPredict.

This module provides functions to set random seeds for reproducibility
across all frameworks (Python, NumPy, TensorFlow).
"""

import os
import random

import numpy as np
import tensorflow as tf


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility across all libraries.

    Sets the random seed for:
    - Python's random module
    - NumPy
    - TensorFlow (including Keras)
    - Environment variables for deterministic operations

    Args:
        seed: Random seed value (default: 42)
    """
    # Python random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # TensorFlow/Keras
    tf.random.set_seed(seed)

    # Set environment variables for determinism
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ["TF_CUDNN_DETERMINISTIC"] = "1"


def get_random_state():
    """
    Get current random state from all frameworks.

    Returns:
        Dictionary containing random states
    """
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        # TensorFlow random state is managed internally
    }


def restore_random_state(state: dict) -> None:
    """
    Restore random state from a saved state dictionary.

    Args:
        state: Dictionary containing random states (from get_random_state)
    """
    if "python" in state:
        random.setstate(state["python"])

    if "numpy" in state:
        np.random.set_state(state["numpy"])
