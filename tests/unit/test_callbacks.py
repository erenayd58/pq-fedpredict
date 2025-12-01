"""
Unit tests for custom callbacks in PQ-FedPredict.

Tests model checkpoint, early stopping, learning rate scheduling,
and metrics logging callbacks.
"""

import json

import numpy as np
import pytest
import tensorflow as tf

from src.models.callbacks import (
    EarlyStoppingWithRestore,
    LearningRateScheduler,
    MetricsLogger,
    ModelCheckpoint,
    get_callbacks,
)


class TestModelCheckpoint:
    """Test suite for ModelCheckpoint callback."""

    @pytest.fixture
    def simple_model(self):
        """Create a simple model for testing."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(10, activation="relu", input_shape=(5,)),
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(
            optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]
        )
        return model

    @pytest.fixture
    def dummy_data(self):
        """Generate dummy training data."""
        x = np.random.randn(100, 5).astype(np.float32)
        y = np.random.randint(0, 2, size=(100, 1)).astype(np.float32)
        return x, y

    def test_checkpoint_creation(self, tmp_path):
        """Test checkpoint callback can be created."""
        checkpoint_path = tmp_path / "model.keras"
        callback = ModelCheckpoint(filepath=checkpoint_path, monitor="val_loss")

        assert callback is not None
        assert callback.monitor == "val_loss"
        assert callback.mode == "min"

    def test_checkpoint_auto_mode_detection(self, tmp_path):
        """Test automatic mode detection based on metric name."""
        # Loss metrics should use 'min' mode
        callback_loss = ModelCheckpoint(
            filepath=tmp_path / "model1.keras",
            monitor="val_loss",
            mode="auto",
        )
        assert callback_loss.mode == "min"

        # Accuracy metrics should use 'max' mode
        callback_acc = ModelCheckpoint(
            filepath=tmp_path / "model2.keras",
            monitor="val_accuracy",
            mode="auto",
        )
        assert callback_acc.mode == "max"

        # F1 metrics should use 'max' mode
        callback_f1 = ModelCheckpoint(
            filepath=tmp_path / "model3.keras",
            monitor="val_f1",
            mode="auto",
        )
        assert callback_f1.mode == "max"

    def test_checkpoint_saves_best_model(self, tmp_path, simple_model, dummy_data):
        """Test that checkpoint saves model when performance improves."""
        x, y = dummy_data
        checkpoint_path = tmp_path / "best_model.keras"

        callback = ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="loss",
            save_best_only=True,
            verbose=0,
        )

        # Train for a few epochs
        simple_model.fit(x, y, epochs=3, callbacks=[callback], verbose=0)

        # Check that model was saved
        assert checkpoint_path.exists()

        # Check that metadata was saved
        metadata_path = tmp_path / "best_model_metadata.json"
        assert metadata_path.exists()

        with open(metadata_path) as f:
            metadata = json.load(f)
            assert "epoch" in metadata
            assert "metrics" in metadata
            assert "monitor" in metadata

    def test_checkpoint_saves_every_epoch(self, tmp_path, simple_model, dummy_data):
        """Test checkpoint saves every epoch when save_best_only=False."""
        x, y = dummy_data
        checkpoint_path = tmp_path / "model_epoch_{epoch:02d}.keras"

        callback = ModelCheckpoint(
            filepath=checkpoint_path,
            save_best_only=False,
            verbose=0,
        )

        # Train for 3 epochs
        simple_model.fit(x, y, epochs=3, callbacks=[callback], verbose=0)

        # Check that models were saved for each epoch
        assert (tmp_path / "model_epoch_01.keras").exists()
        assert (tmp_path / "model_epoch_02.keras").exists()
        assert (tmp_path / "model_epoch_03.keras").exists()


class TestEarlyStoppingWithRestore:
    """Test suite for EarlyStoppingWithRestore callback."""

    @pytest.fixture
    def simple_model(self):
        """Create a simple model for testing."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(10, activation="relu", input_shape=(5,)),
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(
            optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]
        )
        return model

    @pytest.fixture
    def dummy_data(self):
        """Generate dummy training data."""
        x_train = np.random.randn(100, 5).astype(np.float32)
        y_train = np.random.randint(0, 2, size=(100, 1)).astype(np.float32)
        x_val = np.random.randn(20, 5).astype(np.float32)
        y_val = np.random.randint(0, 2, size=(20, 1)).astype(np.float32)
        return (x_train, y_train), (x_val, y_val)

    def test_early_stopping_creation(self):
        """Test early stopping callback can be created."""
        callback = EarlyStoppingWithRestore(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        )

        assert callback is not None
        assert callback.monitor == "val_loss"
        assert callback.patience == 5
        assert callback.restore_best_weights is True

    def test_early_stopping_auto_mode(self):
        """Test automatic mode detection."""
        callback_loss = EarlyStoppingWithRestore(monitor="val_loss", mode="auto")
        assert callback_loss.mode == "min"

        callback_acc = EarlyStoppingWithRestore(monitor="val_accuracy", mode="auto")
        assert callback_acc.mode == "max"

    def test_early_stopping_stops_training(self, simple_model, dummy_data):
        """Test that early stopping stops training when no improvement."""
        (x_train, y_train), (x_val, y_val) = dummy_data

        callback = EarlyStoppingWithRestore(
            monitor="val_loss",
            patience=2,
            verbose=0,
        )

        # Train with early stopping
        history = simple_model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=100,  # Large number to trigger early stopping
            callbacks=[callback],
            verbose=0,
        )

        # Should stop before 100 epochs
        assert len(history.history["loss"]) < 100

    def test_early_stopping_restores_weights(self, simple_model, dummy_data):
        """Test that best weights are restored after early stopping."""
        (x_train, y_train), (x_val, y_val) = dummy_data

        callback = EarlyStoppingWithRestore(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
            verbose=0,
        )

        # Get initial weights
        initial_weights = [w.numpy().copy() for w in simple_model.weights]

        # Train with early stopping
        simple_model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=20,
            callbacks=[callback],
            verbose=0,
        )

        # Final weights should be different from initial
        final_weights = [w.numpy() for w in simple_model.weights]
        assert not all(
            [np.allclose(i, f) for i, f in zip(initial_weights, final_weights)]
        )


class TestLearningRateScheduler:
    """Test suite for LearningRateScheduler callback."""

    @pytest.fixture
    def simple_model(self):
        """Create a simple model for testing."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(10, activation="relu", input_shape=(5,)),
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(optimizer="adam", loss="binary_crossentropy")
        return model

    @pytest.fixture
    def dummy_data(self):
        """Generate dummy training data."""
        x = np.random.randn(100, 5).astype(np.float32)
        y = np.random.randint(0, 2, size=(100, 1)).astype(np.float32)
        return x, y

    def test_scheduler_creation(self):
        """Test learning rate scheduler can be created."""
        callback = LearningRateScheduler(
            schedule="step",
            initial_lr=0.001,
            decay_rate=0.5,
            decay_steps=10,
        )

        assert callback is not None
        assert callback.schedule == "step"
        assert callback.initial_lr == 0.001

    def test_step_decay_schedule(self, simple_model, dummy_data):
        """Test step decay learning rate schedule."""
        x, y = dummy_data

        callback = LearningRateScheduler(
            schedule="step",
            initial_lr=0.1,
            decay_rate=0.5,
            decay_steps=2,
            verbose=0,
        )

        # Train for several epochs
        simple_model.fit(x, y, epochs=6, callbacks=[callback], verbose=0)

        # Learning rate should have decayed
        final_lr = tf.keras.backend.get_value(simple_model.optimizer.learning_rate)
        # After 6 epochs (0-5) with decay_steps=2:
        # epoch 5 // 2 = 2, so 0.1 * 0.5^2 = 0.025
        expected_lr = 0.1 * (0.5**2)
        assert np.isclose(final_lr, expected_lr, rtol=1e-5)

    def test_exponential_decay_schedule(self, simple_model, dummy_data):
        """Test exponential decay learning rate schedule."""
        x, y = dummy_data

        callback = LearningRateScheduler(
            schedule="exponential",
            initial_lr=0.1,
            decay_rate=0.1,
            verbose=0,
        )

        simple_model.fit(x, y, epochs=5, callbacks=[callback], verbose=0)

        # Learning rate should have decayed exponentially
        final_lr = tf.keras.backend.get_value(simple_model.optimizer.learning_rate)
        assert final_lr < 0.1

    def test_cosine_decay_schedule(self, simple_model, dummy_data):
        """Test cosine annealing learning rate schedule."""
        x, y = dummy_data

        callback = LearningRateScheduler(
            schedule="cosine",
            initial_lr=0.1,
            decay_steps=10,
            min_lr=1e-5,
            verbose=0,
        )

        simple_model.fit(x, y, epochs=5, callbacks=[callback], verbose=0)

        # Learning rate should be between min and max
        final_lr = tf.keras.backend.get_value(simple_model.optimizer.learning_rate)
        assert 1e-5 <= final_lr <= 0.1

    def test_custom_schedule_function(self, simple_model, dummy_data):
        """Test custom learning rate schedule function."""
        x, y = dummy_data

        def custom_schedule(epoch, initial_lr):
            """Custom schedule that halves LR every epoch."""
            return initial_lr * (0.5**epoch)

        callback = LearningRateScheduler(
            schedule=custom_schedule,
            initial_lr=0.1,
            verbose=0,
        )

        simple_model.fit(x, y, epochs=3, callbacks=[callback], verbose=0)

        # After 3 epochs: LR applied at epoch begin
        # so final is 0.1 * 0.5^2 = 0.025
        final_lr = tf.keras.backend.get_value(simple_model.optimizer.learning_rate)
        expected_lr = 0.1 * (0.5**2)  # Epoch 2 (0-indexed)
        assert np.isclose(final_lr, expected_lr, rtol=1e-5)

    def test_min_lr_bound(self, simple_model, dummy_data):
        """Test that learning rate doesn't go below minimum."""
        x, y = dummy_data

        callback = LearningRateScheduler(
            schedule="step",
            initial_lr=0.1,
            decay_rate=0.1,
            decay_steps=1,
            min_lr=1e-4,
            verbose=0,
        )

        simple_model.fit(x, y, epochs=10, callbacks=[callback], verbose=0)

        final_lr = tf.keras.backend.get_value(simple_model.optimizer.learning_rate)
        assert final_lr >= 1e-4 or np.isclose(final_lr, 1e-4, rtol=1e-5)


class TestMetricsLogger:
    """Test suite for MetricsLogger callback."""

    @pytest.fixture
    def simple_model(self):
        """Create a simple model for testing."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(10, activation="relu", input_shape=(5,)),
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(
            optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]
        )
        return model

    @pytest.fixture
    def dummy_data(self):
        """Generate dummy training data."""
        x = np.random.randn(100, 5).astype(np.float32)
        y = np.random.randint(0, 2, size=(100, 1)).astype(np.float32)
        return x, y

    def test_logger_creation(self, tmp_path):
        """Test metrics logger can be created."""
        log_file = tmp_path / "metrics.json"
        callback = MetricsLogger(log_file=log_file)

        assert callback is not None
        assert callback.log_file == log_file

    def test_logger_saves_epoch_logs(self, tmp_path, simple_model, dummy_data):
        """Test that metrics logger saves epoch logs."""
        x, y = dummy_data
        log_file = tmp_path / "metrics.json"

        callback = MetricsLogger(log_file=log_file, compute_on_batch=False)

        simple_model.fit(x, y, epochs=3, callbacks=[callback], verbose=0)

        # Check that log file was created
        assert log_file.exists()

        # Load and verify logs
        with open(log_file) as f:
            logs = json.load(f)

        assert "epoch_logs" in logs
        assert len(logs["epoch_logs"]) == 3
        assert "loss" in logs["epoch_logs"][0]

    def test_logger_saves_batch_logs(self, tmp_path, simple_model, dummy_data):
        """Test that metrics logger saves batch logs when enabled."""
        x, y = dummy_data
        log_file = tmp_path / "metrics.json"

        callback = MetricsLogger(
            log_file=log_file,
            compute_on_batch=True,
            log_frequency=10,
        )

        simple_model.fit(x, y, epochs=2, batch_size=10, callbacks=[callback], verbose=0)

        # Check that log file was created
        assert log_file.exists()

        # Load and verify logs
        with open(log_file) as f:
            logs = json.load(f)

        assert "batch_logs" in logs
        # Should have some batch logs
        assert len(logs["batch_logs"]) > 0


class TestCallbackFactory:
    """Test suite for callback factory function."""

    def test_get_callbacks_creates_all(self, tmp_path):
        """Test factory function creates all standard callbacks."""
        checkpoint_path = tmp_path / "model.keras"

        callbacks = get_callbacks(
            checkpoint_path=checkpoint_path,
            monitor="val_loss",
            patience=10,
            lr_schedule="step",
            initial_lr=0.001,
            verbose=0,
        )

        assert len(callbacks) == 4
        assert any(isinstance(cb, ModelCheckpoint) for cb in callbacks)
        assert any(isinstance(cb, EarlyStoppingWithRestore) for cb in callbacks)
        assert any(isinstance(cb, LearningRateScheduler) for cb in callbacks)
        assert any(isinstance(cb, tf.keras.callbacks.TensorBoard) for cb in callbacks)

    def test_get_callbacks_with_custom_params(self, tmp_path):
        """Test factory function with custom parameters."""
        checkpoint_path = tmp_path / "custom_model.keras"

        callbacks = get_callbacks(
            checkpoint_path=checkpoint_path,
            monitor="val_accuracy",
            patience=5,
            lr_schedule="exponential",
            initial_lr=0.01,
            verbose=1,
        )

        # Find early stopping callback
        early_stop = next(
            cb for cb in callbacks if isinstance(cb, EarlyStoppingWithRestore)
        )
        assert early_stop.monitor == "val_accuracy"
        assert early_stop.patience == 5


class TestCallbackIntegration:
    """Integration tests for callbacks with models."""

    @pytest.fixture
    def training_setup(self, tmp_path):
        """Create model, data, and callbacks for integration testing."""
        # Create model
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(10, activation="relu", input_shape=(5,)),
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )

        # Create data
        x_train = np.random.randn(100, 5).astype(np.float32)
        y_train = np.random.randint(0, 2, size=(100, 1)).astype(np.float32)
        x_val = np.random.randn(20, 5).astype(np.float32)
        y_val = np.random.randint(0, 2, size=(20, 1)).astype(np.float32)

        # Create callbacks
        callbacks = get_callbacks(
            checkpoint_path=tmp_path / "model.keras",
            monitor="val_loss",
            patience=5,
            verbose=0,
        )

        return model, (x_train, y_train), (x_val, y_val), callbacks

    def test_full_training_with_callbacks(self, training_setup):
        """Test full training loop with all callbacks."""
        model, (x_train, y_train), (x_val, y_val), callbacks = training_setup

        history = model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=10,
            callbacks=callbacks,
            verbose=0,
        )

        assert "loss" in history.history
        assert "val_loss" in history.history
        assert len(history.history["loss"]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
