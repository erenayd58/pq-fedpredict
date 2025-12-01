"""
Models module for PQ-FedPredict.

This module provides deep learning models for CNC predictive maintenance,
including advanced CNN-BiLSTM architectures with multi-task learning.
"""

from src.models.base_model import BaseModel
from src.models.callbacks import (
    EarlyStoppingWithRestore,
    LearningRateScheduler,
    MetricsLogger,
    ModelCheckpoint,
    get_callbacks,
)
from src.models.cnn_bilstm_v2 import CNNBiLSTMV2, create_model
from src.models.layers import ResidualBlock1D, TemporalAttention
from src.models.losses import FocalLoss, MultiTaskLoss, WeightedMAELoss, get_loss

__all__ = [
    # Base classes
    "BaseModel",
    # Models
    "CNNBiLSTMV2",
    "create_model",
    # Layers
    "TemporalAttention",
    "ResidualBlock1D",
    # Losses
    "FocalLoss",
    "WeightedMAELoss",
    "MultiTaskLoss",
    "get_loss",
    # Callbacks
    "ModelCheckpoint",
    "EarlyStoppingWithRestore",
    "LearningRateScheduler",
    "MetricsLogger",
    "get_callbacks",
]
