"""
Custom callbacks for model training in PQ-FedPredict.

This module implements specialized callbacks for model checkpointing,
early stopping, learning rate scheduling, and training monitoring.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import tensorflow as tf
from tensorflow import keras


class ModelCheckpoint(keras.callbacks.Callback):
    """
    Enhanced model checkpoint callback with additional features.

    Saves the model after every epoch if validation performance improves,
    with support for saving best weights, optimizer state, and training metadata.

    Args:
        filepath: Path to save the model file
        monitor: Metric name to monitor
        mode: One of {'min', 'max', 'auto'}
        save_best_only: Save only when monitored metric improves
        save_weights_only: Save only model weights (not full model)
        save_freq: Frequency of saving ('epoch' or integer)
        verbose: Verbosity mode (0 or 1)
    """

    def __init__(
        self,
        filepath: Union[str, Path],
        monitor: str = "val_loss",
        mode: str = "auto",
        save_best_only: bool = True,
        save_weights_only: bool = False,
        save_freq: Union[str, int] = "epoch",
        verbose: int = 1,
    ):
        """
        Initialize ModelCheckpoint callback.

        Args:
            filepath: Path template for saving models
            monitor: Metric to monitor
            mode: Optimization direction ('min', 'max', or 'auto')
            save_best_only: Only save when performance improves
            save_weights_only: Save only weights
            save_freq: Save frequency
            verbose: Verbosity level
        """
        super().__init__()
        self.filepath = Path(filepath)
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.save_weights_only = save_weights_only
        self.save_freq = save_freq
        self.verbose = verbose

        # Determine optimization direction
        if mode == "auto":
            if "acc" in monitor or "auc" in monitor or "f1" in monitor:
                self.mode = "max"
            else:
                self.mode = "min"
        else:
            self.mode = mode

        # Initialize best value
        if self.mode == "min":
            self.best = np.inf
            self.monitor_op = np.less
        else:
            self.best = -np.inf
            self.monitor_op = np.greater

        # Create directory if needed
        self.filepath.parent.mkdir(parents=True, exist_ok=True)

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        """
        Called at the end of each epoch.

        Args:
            epoch: Current epoch number
            logs: Dictionary of metrics
        """
        logs = logs or {}
        current = logs.get(self.monitor)

        # Check if should save
        if self.save_best_only:
            # For best-only mode, we need the monitored metric
            if current is None:
                if self.verbose:
                    print(
                        f"\nWarning: Metric '{self.monitor}' not found in logs. "
                        f"Available metrics: {list(logs.keys())}"
                    )
                return

            if self.monitor_op(current, self.best):
                if self.verbose:
                    print(
                        f"\nEpoch {epoch + 1}: {self.monitor} improved "
                        f"from {self.best:.5f} to {current:.5f}, "
                        f"saving model to {self.filepath}"
                    )
                self.best = current
                self._save_model(epoch, logs)
        else:
            # Save every epoch regardless of metric
            if self.verbose:
                print(f"\nEpoch {epoch + 1}: saving model to {self.filepath}")
            self._save_model(epoch, logs)

    def _save_model(self, epoch: int, logs: Dict[str, float]) -> None:
        """
        Save the model and metadata.

        Args:
            epoch: Current epoch number
            logs: Training metrics
        """
        # Format filepath with epoch
        filepath = str(self.filepath).format(epoch=epoch + 1, **logs)
        filepath = Path(filepath)

        # Save model or weights
        if self.save_weights_only:
            self.model.save_weights(filepath)
        else:
            self.model.save(filepath)

        # Save metadata
        metadata = {
            "epoch": epoch + 1,
            "metrics": {k: float(v) for k, v in logs.items()},
            "best_value": float(self.best),
            "monitor": self.monitor,
        }

        metadata_path = filepath.parent / f"{filepath.stem}_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)


class EarlyStoppingWithRestore(keras.callbacks.Callback):
    """
    Enhanced early stopping that restores best weights.

    Stops training when a monitored metric has stopped improving,
    and restores the model weights from the epoch with the best value.

    Args:
        monitor: Metric name to monitor
        patience: Number of epochs with no improvement to wait
        mode: One of {'min', 'max', 'auto'}
        min_delta: Minimum change to qualify as improvement
        restore_best_weights: Restore weights from best epoch
        verbose: Verbosity mode
        baseline: Baseline value for the monitored metric
    """

    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 10,
        mode: str = "auto",
        min_delta: float = 0.0,
        restore_best_weights: bool = True,
        verbose: int = 1,
        baseline: Optional[float] = None,
    ):
        """
        Initialize EarlyStoppingWithRestore callback.

        Args:
            monitor: Metric to monitor
            patience: Epochs to wait before stopping
            mode: Optimization direction
            min_delta: Minimum improvement threshold
            restore_best_weights: Whether to restore best weights
            verbose: Verbosity level
            baseline: Baseline metric value
        """
        super().__init__()
        self.monitor = monitor
        self.patience = patience
        self.min_delta = abs(min_delta)
        self.restore_best_weights = restore_best_weights
        self.verbose = verbose
        self.baseline = baseline

        # Determine optimization direction
        if mode == "auto":
            if "acc" in monitor or "auc" in monitor or "f1" in monitor:
                self.mode = "max"
            else:
                self.mode = "min"
        else:
            self.mode = mode

        # Initialize tracking variables
        if self.mode == "min":
            self.monitor_op = np.less
            self.min_delta *= -1
        else:
            self.monitor_op = np.greater
            self.min_delta *= 1

        self.wait = 0
        self.stopped_epoch = 0
        self.best = None
        self.best_weights = None
        self.best_epoch = 0

    def on_train_begin(self, logs: Optional[Dict] = None) -> None:
        """
        Called at the beginning of training.

        Args:
            logs: Currently unused
        """
        self.wait = 0
        self.stopped_epoch = 0

        if self.baseline is not None:
            self.best = self.baseline
        else:
            self.best = np.inf if self.mode == "min" else -np.inf

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        """
        Called at the end of each epoch.

        Args:
            epoch: Current epoch number
            logs: Dictionary of metrics
        """
        logs = logs or {}
        current = logs.get(self.monitor)

        if current is None:
            if self.verbose:
                print(
                    f"\nWarning: Early stopping metric '{self.monitor}' not found. "
                    f"Available metrics: {list(logs.keys())}"
                )
            return

        # Check if improvement
        if self.monitor_op(current - self.min_delta, self.best):
            self.best = current
            self.wait = 0
            self.best_epoch = epoch
            if self.restore_best_weights:
                self.best_weights = self.model.get_weights()
            if self.verbose:
                print(
                    f"\nEpoch {epoch + 1}: {self.monitor} improved to {current:.5f}, "
                    f"resetting patience."
                )
        else:
            self.wait += 1
            if self.verbose:
                print(
                    f"\nEpoch {epoch + 1}: {self.monitor} did not improve "
                    f"from {self.best:.5f}. Patience: {self.wait}/{self.patience}"
                )

            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                self.model.stop_training = True
                if self.restore_best_weights and self.best_weights is not None:
                    if self.verbose:
                        print(
                            f"\nRestoring model weights "
                            f"from epoch {self.best_epoch + 1}."
                        )
                    self.model.set_weights(self.best_weights)

    def on_train_end(self, logs: Optional[Dict] = None) -> None:
        """
        Called at the end of training.

        Args:
            logs: Currently unused
        """
        if self.stopped_epoch > 0 and self.verbose:
            print(
                f"\nEarly stopping triggered at epoch {self.stopped_epoch + 1}. "
                f"Best {self.monitor}: {self.best:.5f} at epoch {self.best_epoch + 1}."
            )


class LearningRateScheduler(keras.callbacks.Callback):
    """
    Custom learning rate scheduler with multiple strategies.

    Supports various learning rate schedules including step decay,
    exponential decay, cosine annealing, and warm restarts.

    Args:
        schedule: Schedule type ('step', 'exponential', 'cosine', or callable)
        initial_lr: Initial learning rate
        decay_rate: Decay rate for step/exponential schedules
        decay_steps: Steps between decay for step schedule
        min_lr: Minimum learning rate
        verbose: Verbosity mode
    """

    def __init__(
        self,
        schedule: Union[str, callable] = "step",
        initial_lr: float = 0.001,
        decay_rate: float = 0.5,
        decay_steps: int = 10,
        min_lr: float = 1e-7,
        verbose: int = 1,
    ):
        """
        Initialize LearningRateScheduler callback.

        Args:
            schedule: Schedule type or custom function
            initial_lr: Starting learning rate
            decay_rate: Rate of decay
            decay_steps: Epochs between decays
            min_lr: Minimum LR bound
            verbose: Verbosity level
        """
        super().__init__()
        self.schedule = schedule
        self.initial_lr = initial_lr
        self.decay_rate = decay_rate
        self.decay_steps = decay_steps
        self.min_lr = min_lr
        self.verbose = verbose

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """
        Update learning rate at the beginning of each epoch.

        Args:
            epoch: Current epoch number
            logs: Currently unused
        """
        if not hasattr(self.model.optimizer, "learning_rate"):
            raise ValueError("Optimizer must have a 'learning_rate' attribute.")

        # Compute new learning rate
        if callable(self.schedule):
            lr = self.schedule(epoch, self.initial_lr)
        elif self.schedule == "step":
            lr = self.initial_lr * (self.decay_rate ** (epoch // self.decay_steps))
        elif self.schedule == "exponential":
            lr = self.initial_lr * np.exp(-self.decay_rate * epoch)
        elif self.schedule == "cosine":
            # Cosine annealing
            lr = self.min_lr + (self.initial_lr - self.min_lr) * 0.5 * (
                1 + np.cos(np.pi * epoch / self.decay_steps)
            )
        else:
            raise ValueError(
                f"Unknown schedule: {self.schedule}. "
                f"Use 'step', 'exponential', 'cosine', or provide a callable."
            )

        # Apply minimum learning rate
        lr = max(lr, self.min_lr)

        # Update optimizer - Keras 3.x compatible
        if hasattr(self.model.optimizer.learning_rate, "assign"):
            # Learning rate is a Variable
            self.model.optimizer.learning_rate.assign(lr)
        else:
            # Fallback for older versions
            tf.keras.backend.set_value(self.model.optimizer.learning_rate, lr)

        if self.verbose:
            print(f"\nEpoch {epoch + 1}: Learning rate is {lr:.6e}.")


class TimeHistory(keras.callbacks.Callback):
    """
    Callback to track training time per epoch and batch.

    Records timing information for training epochs and batches,
    useful for performance monitoring and optimization.

    Attributes:
        times: List of epoch durations
        batch_times: List of batch durations (if track_batches=True)
        total_time: Total training time
    """

    def __init__(self, track_batches: bool = False):
        """
        Initialize TimeHistory callback.

        Args:
            track_batches: Whether to track individual batch times
        """
        super().__init__()
        self.track_batches = track_batches
        self.times: List[float] = []
        self.batch_times: List[float] = []
        self.total_time: float = 0.0
        self.epoch_start_time: Optional[float] = None
        self.batch_start_time: Optional[float] = None
        self.train_start_time: Optional[float] = None

    def on_train_begin(self, logs: Optional[Dict] = None) -> None:
        """Record training start time."""
        self.train_start_time = time.time()
        self.times = []
        self.batch_times = []

    def on_train_end(self, logs: Optional[Dict] = None) -> None:
        """Calculate total training time."""
        if self.train_start_time:
            self.total_time = time.time() - self.train_start_time

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Record epoch start time."""
        self.epoch_start_time = time.time()

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Calculate and store epoch duration."""
        if self.epoch_start_time:
            epoch_time = time.time() - self.epoch_start_time
            self.times.append(epoch_time)

    def on_batch_begin(self, batch: int, logs: Optional[Dict] = None) -> None:
        """Record batch start time if tracking batches."""
        if self.track_batches:
            self.batch_start_time = time.time()

    def on_batch_end(self, batch: int, logs: Optional[Dict] = None) -> None:
        """Calculate and store batch duration if tracking batches."""
        if self.track_batches and self.batch_start_time:
            batch_time = time.time() - self.batch_start_time
            self.batch_times.append(batch_time)


class MetricsLogger(keras.callbacks.Callback):
    """
    Callback to log additional custom metrics during training.

    Computes and logs custom metrics that may not be available as
    standard Keras metrics, useful for monitoring specific aspects
    of model performance.

    Args:
        log_file: Path to save metrics log
        log_frequency: Log every N batches
        compute_on_batch: Whether to compute metrics per batch
    """

    def __init__(
        self,
        log_file: Optional[Union[str, Path]] = None,
        log_frequency: int = 100,
        compute_on_batch: bool = False,
    ):
        """
        Initialize MetricsLogger callback.

        Args:
            log_file: Path to log file
            log_frequency: Batches between logs
            compute_on_batch: Compute per batch or per epoch
        """
        super().__init__()
        self.log_file = Path(log_file) if log_file else None
        self.log_frequency = log_frequency
        self.compute_on_batch = compute_on_batch
        self.batch_logs = []
        self.epoch_logs = []

        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def on_batch_end(self, batch: int, logs: Optional[Dict] = None) -> None:
        """
        Called at the end of each training batch.

        Args:
            batch: Batch index
            logs: Metric values
        """
        if self.compute_on_batch and logs:
            if batch % self.log_frequency == 0:
                self.batch_logs.append({"batch": batch, **logs})

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """
        Called at the end of each epoch.

        Args:
            epoch: Epoch index
            logs: Metric values
        """
        if logs:
            self.epoch_logs.append({"epoch": epoch + 1, **logs})

    def on_train_end(self, logs: Optional[Dict] = None) -> None:
        """
        Save all logs at the end of training.

        Args:
            logs: Currently unused
        """
        if self.log_file and self.epoch_logs:
            with open(self.log_file, "w") as f:
                json.dump(
                    {
                        "epoch_logs": self.epoch_logs,
                        "batch_logs": self.batch_logs if self.compute_on_batch else [],
                    },
                    f,
                    indent=2,
                )


def get_callbacks(
    checkpoint_path: Union[str, Path],
    monitor: str = "val_loss",
    patience: int = 10,
    lr_schedule: str = "step",
    initial_lr: float = 0.001,
    verbose: int = 1,
) -> list:
    """
    Factory function to create a standard set of callbacks.

    Args:
        checkpoint_path: Path for model checkpoints
        monitor: Metric to monitor
        patience: Early stopping patience
        lr_schedule: Learning rate schedule type
        initial_lr: Initial learning rate
        verbose: Verbosity level

    Returns:
        List of callback instances
    """
    callbacks = [
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor=monitor,
            save_best_only=True,
            verbose=verbose,
        ),
        EarlyStoppingWithRestore(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            verbose=verbose,
        ),
        LearningRateScheduler(
            schedule=lr_schedule,
            initial_lr=initial_lr,
            verbose=verbose,
        ),
        keras.callbacks.TensorBoard(
            log_dir=Path(checkpoint_path).parent / "logs",
            histogram_freq=1,
            write_graph=True,
            update_freq="epoch",
        ),
    ]

    return callbacks
