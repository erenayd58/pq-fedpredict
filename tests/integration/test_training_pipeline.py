"""
Integration tests for end-to-end training pipeline.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from src.train.config import DataConfig, OptimizerConfig, TrainingConfig
from src.train.trainer import Trainer


@pytest.fixture
def dummy_training_dataset(tmp_path):
    """Create a complete dummy dataset for training."""
    dataset_dir = tmp_path / "training_dataset"
    dataset_dir.mkdir()

    # Create larger dataset for training
    n_samples = 200
    seq_len = 256
    n_channels = 8
    n_classes = 10

    # Generate synthetic data with some structure
    X = np.random.randn(n_samples, seq_len, n_channels).astype(np.float32)

    # Add some class-specific patterns
    y = np.random.randint(0, n_classes, n_samples)
    for i in range(n_samples):
        class_id = y[i]
        # Add class-specific frequency component
        t = np.linspace(0, 2 * np.pi, seq_len)
        X[i, :, 0] += 0.5 * np.sin((class_id + 1) * t)

    # Generate RUL labels
    rul = np.random.uniform(10, 200, n_samples).astype(np.float32)

    # Save data
    npz_path = dataset_dir / "train_data.npz"
    np.savez(npz_path, X=X, y=y, rul=rul)

    # Create index.jsonl
    index_path = dataset_dir / "index.jsonl"
    index_entry = {
        "data_relpath": "train_data.npz",
        "n_samples": n_samples,
        "channels": [f"ch{i}" for i in range(n_channels)],
    }

    with open(index_path, "w") as f:
        json.dump(index_entry, f)
        f.write("\n")

    return dataset_dir, n_samples, seq_len, n_channels, n_classes


@pytest.fixture
def training_config(dummy_training_dataset, tmp_path):
    """Create training configuration."""
    dataset_dir, n_samples, seq_len, n_channels, n_classes = dummy_training_dataset

    config = TrainingConfig(
        project_name="test-pq-fedpredict",
        experiment_name="test-training",
        run_name="test-run-001",
        seed=42,
        epochs=3,  # Few epochs for testing
        mixed_precision=False,  # Disable for testing
        tensorboard=False,  # Disable for testing
        mlflow=False,  # Disable for testing
        output_dir=str(tmp_path / "models"),
        log_dir=str(tmp_path / "logs"),
    )

    # Configure data
    config.data = DataConfig(
        dataset_path=str(dataset_dir),
        batch_size=16,
        validation_split=0.2,
        test_split=0.2,
        shuffle=True,
        class_weight=None,
        cache=False,
    )

    # Configure optimizer
    config.optimizer = OptimizerConfig(
        name="adam",
        learning_rate=0.001,
        clipnorm=1.0,
    )

    # Disable callbacks for testing
    config.early_stopping.enabled = False
    config.checkpoint.enabled = True
    config.checkpoint.filepath = str(tmp_path / "models" / "checkpoint.keras")

    # Disable augmentation for testing
    config.augmentation.enabled = False

    return config


def test_trainer_initialization(training_config):
    """Test trainer initialization."""
    trainer = Trainer(config=training_config)

    assert trainer.config == training_config
    assert trainer.model is None
    assert trainer.history is None


def test_end_to_end_training(training_config, dummy_training_dataset):
    """Test complete training pipeline."""
    dataset_dir, n_samples, seq_len, n_channels, n_classes = dummy_training_dataset

    # Create trainer
    trainer = Trainer(config=training_config)

    # Create simple model config
    model_config = {
        "cnn_filters": [32, 64],
        "cnn_kernels": [7, 5],
        "pool_sizes": [2, 2],
        "use_residual": False,
        "bilstm_units": 64,
        "use_attention": False,
        "dropout": 0.3,
        "batch_norm": True,
        "dense_units": [128],
        "multi_task": True,
        "activation": "relu",
    }

    # Train model
    history = trainer.fit(model_config=model_config)

    # Check training completed
    assert history is not None
    assert trainer.model is not None

    # Check history contains expected keys
    if hasattr(history, "history"):
        assert "loss" in history.history
        assert "val_loss" in history.history
        assert len(history.history["loss"]) == training_config.epochs


def test_training_with_augmentation(training_config, dummy_training_dataset):
    """Test training with data augmentation."""
    dataset_dir, n_samples, seq_len, n_channels, n_classes = dummy_training_dataset

    # Enable augmentation
    training_config.augmentation.enabled = True
    training_config.augmentation.jitter_std = 0.01
    training_config.augmentation.scaling_prob = 0.5
    training_config.epochs = 2  # Reduce for speed

    # Create trainer
    trainer = Trainer(config=training_config)

    # Simple model config - single task (no RUL)
    model_config = {
        "cnn_filters": [32],
        "cnn_kernels": [7],
        "pool_sizes": [2],
        "use_residual": False,
        "bilstm_units": 32,
        "use_attention": False,
        "dropout": 0.2,
        "multi_task": False,
    }

    # Train
    history = trainer.fit(model_config=model_config)

    # Check augmenter was created
    assert trainer.augmenter is not None

    # Check training completed
    assert history is not None


def test_training_with_class_weights(training_config, dummy_training_dataset):
    """Test training with class weighting."""
    dataset_dir, n_samples, seq_len, n_channels, n_classes = dummy_training_dataset

    # Enable class weighting
    training_config.data.class_weight = "auto"

    # Create trainer
    trainer = Trainer(config=training_config)

    # Simple model
    model_config = {
        "cnn_filters": [32],
        "bilstm_units": 32,
        "use_attention": False,
        "multi_task": False,
    }

    # Train
    history = trainer.fit(model_config=model_config)

    assert history is not None


def test_model_checkpoint_saving(training_config, dummy_training_dataset):
    """Test model checkpoint saving."""
    dataset_dir, n_samples, seq_len, n_channels, n_classes = dummy_training_dataset

    # Enable checkpointing
    training_config.checkpoint.enabled = True
    training_config.checkpoint.save_best_only = True

    # Create trainer
    trainer = Trainer(config=training_config)

    # Simple model
    model_config = {
        "cnn_filters": [32],
        "bilstm_units": 32,
        "multi_task": False,
    }

    # Train
    trainer.fit(model_config=model_config)

    # Check checkpoint file exists
    checkpoint_path = Path(training_config.checkpoint.filepath)
    assert checkpoint_path.exists()


def test_prediction_after_training(training_config, dummy_training_dataset):
    """Test making predictions after training."""
    dataset_dir, n_samples, seq_len, n_channels, n_classes = dummy_training_dataset

    # Create and train
    trainer = Trainer(config=training_config)

    model_config = {
        "cnn_filters": [32],
        "bilstm_units": 32,
        "multi_task": False,
    }

    trainer.fit(model_config=model_config)

    # Create test data
    X_test = np.random.randn(10, seq_len, n_channels).astype(np.float32)

    # Make predictions
    predictions = trainer.predict(X_test)

    # Check predictions shape
    assert predictions.shape[0] == 10
    assert predictions.shape[1] == n_classes


def test_evaluation_after_training(training_config, dummy_training_dataset):
    """Test evaluation after training."""
    dataset_dir, n_samples, seq_len, n_channels, n_classes = dummy_training_dataset

    # Create and train
    trainer = Trainer(config=training_config)

    model_config = {
        "cnn_filters": [32],
        "bilstm_units": 32,
        "multi_task": False,
    }

    trainer.fit(model_config=model_config)

    # Create test data
    X_test = np.random.randn(20, seq_len, n_channels).astype(np.float32)
    y_test = np.random.randint(0, n_classes, 20)
    y_test_cat = tf.keras.utils.to_categorical(y_test, num_classes=n_classes)

    # Evaluate
    metrics = trainer.evaluate(X_test, y_test_cat)

    # Check metrics returned
    assert isinstance(metrics, dict)
    assert "loss" in metrics


def test_training_different_optimizers(training_config, dummy_training_dataset):
    """Test training with different optimizers."""
    dataset_dir, n_samples, seq_len, n_channels, n_classes = dummy_training_dataset

    optimizers = ["adam", "sgd", "rmsprop"]

    for opt_name in optimizers:
        # Update config
        training_config.optimizer.name = opt_name
        training_config.run_name = f"test-{opt_name}"

        # Create trainer
        trainer = Trainer(config=training_config)

        # Simple model
        model_config = {
            "cnn_filters": [32],
            "bilstm_units": 32,
            "multi_task": False,
        }

        # Train
        history = trainer.fit(model_config=model_config)

        assert history is not None, f"Training failed with optimizer: {opt_name}"


def test_learning_rate_schedule(training_config, dummy_training_dataset):
    """Test training with learning rate schedule."""
    dataset_dir, n_samples, seq_len, n_channels, n_classes = dummy_training_dataset

    # Enable LR schedule
    training_config.lr_schedule.type = "step"
    training_config.lr_schedule.decay_rate = 0.5
    training_config.lr_schedule.decay_steps = 2
    training_config.epochs = 5

    # Create trainer
    trainer = Trainer(config=training_config)

    # Simple model
    model_config = {
        "cnn_filters": [32],
        "bilstm_units": 32,
        "multi_task": False,
    }

    # Train
    history = trainer.fit(model_config=model_config)

    assert history is not None


def test_multi_task_training(training_config, dummy_training_dataset):
    """Test multi-task learning (classification + RUL)."""
    dataset_dir, n_samples, seq_len, n_channels, n_classes = dummy_training_dataset

    # Create trainer
    trainer = Trainer(config=training_config)

    # Multi-task model config
    model_config = {
        "cnn_filters": [32, 64],
        "bilstm_units": 64,
        "multi_task": True,
        "use_attention": False,
    }

    # Train
    history = trainer.fit(model_config=model_config)

    assert history is not None

    # Check model has multiple outputs
    assert trainer.model is not None

    # Make prediction and check format
    X_test = np.random.randn(5, seq_len, n_channels).astype(np.float32)
    predictions = trainer.predict(X_test)

    # Multi-task should return tuple or dict
    assert isinstance(predictions, (tuple, dict, list))


def test_config_save_and_load(training_config, tmp_path):
    """Test saving and loading configuration."""
    # Save config
    config_path = tmp_path / "test_config.yaml"
    training_config.save(config_path)

    assert config_path.exists()

    # Load config
    loaded_config = TrainingConfig.from_file(config_path)

    assert loaded_config.project_name == training_config.project_name
    assert loaded_config.epochs == training_config.epochs
    assert loaded_config.data.batch_size == training_config.data.batch_size


def test_resume_from_checkpoint(training_config, dummy_training_dataset, tmp_path):
    """Test resuming training from checkpoint."""
    dataset_dir, n_samples, seq_len, n_channels, n_classes = dummy_training_dataset

    # First training
    trainer1 = Trainer(config=training_config)
    model_config = {
        "cnn_filters": [32],
        "bilstm_units": 32,
        "multi_task": False,
    }

    trainer1.fit(model_config=model_config)

    # Save model
    model_path = tmp_path / "saved_model.keras"
    trainer1.model.save(str(model_path))

    # Resume training
    training_config.initial_epoch = training_config.epochs
    training_config.epochs = training_config.epochs + 2

    trainer2 = Trainer(config=training_config, resume_from=str(model_path))
    history2 = trainer2.fit(model_config=model_config)

    assert history2 is not None


@pytest.mark.slow
def test_full_training_cycle(training_config, dummy_training_dataset):
    """
    Full integration test: train, evaluate, predict.

    This test runs a complete training cycle with all features enabled.
    """
    dataset_dir, n_samples, seq_len, n_channels, n_classes = dummy_training_dataset

    # Enable all features
    training_config.epochs = 5
    training_config.augmentation.enabled = True
    training_config.data.class_weight = "auto"
    training_config.early_stopping.enabled = True
    training_config.early_stopping.patience = 3
    training_config.lr_schedule.type = "reduce_on_plateau"

    # Create trainer
    trainer = Trainer(config=training_config)

    # Advanced model config
    model_config = {
        "cnn_filters": [32, 64, 128],
        "cnn_kernels": [7, 5, 3],
        "pool_sizes": [2, 2, 2],
        "use_residual": True,
        "bilstm_units": 128,
        "use_attention": True,
        "attention_units": 64,
        "dropout": 0.3,
        "batch_norm": True,
        "dense_units": [256, 128],
        "multi_task": True,
        "activation": "relu",
    }

    # Train
    history = trainer.fit(model_config=model_config)

    assert history is not None
    assert trainer.model is not None

    # Evaluate
    X_test = np.random.randn(20, seq_len, n_channels).astype(np.float32)
    y_test = np.random.randint(0, n_classes, 20)
    y_test_cat = tf.keras.utils.to_categorical(y_test, num_classes=n_classes)
    rul_test = np.random.uniform(10, 200, 20).astype(np.float32)

    metrics = trainer.evaluate(X_test, y_test_cat, rul_test)
    assert "loss" in metrics

    # Predict
    predictions = trainer.predict(X_test)
    assert predictions is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
