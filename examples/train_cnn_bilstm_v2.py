"""
Example training script for CNN-BiLSTM v2 model.

This script demonstrates how to train the advanced multi-task model
for CNC predictive maintenance with proper configuration, callbacks,
and monitoring.

Usage:
    python examples/train_cnn_bilstm_v2.py --config config/model_config_v2.yaml
"""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml

from src.models import CNNBiLSTMV2, get_callbacks
from src.models.losses import FocalLoss, WeightedMAELoss
from src.utils.seed import set_seed


def load_config(config_path: str) -> dict:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return config


def setup_hardware(config: dict) -> None:
    """
    Configure hardware settings (GPU memory growth, mixed precision, etc.).

    Args:
        config: Configuration dictionary
    """
    # Set up GPU memory growth
    if config["hardware"].get("gpu_memory_growth", True):
        physical_devices = tf.config.list_physical_devices("GPU")
        if physical_devices:
            for device in physical_devices:
                tf.config.experimental.set_memory_growth(device, True)
            print(f"Found {len(physical_devices)} GPU(s), enabled memory growth")

    # Enable mixed precision training
    if config["train"].get("mixed_precision", False):
        policy = tf.keras.mixed_precision.Policy("mixed_float16")
        tf.keras.mixed_precision.set_global_policy(policy)
        print("Mixed precision training enabled")


def load_data(config: dict) -> tuple:
    """
    Load and prepare training data.

    Args:
        config: Configuration dictionary

    Returns:
        Tuple of (x_train, y_train, x_val, y_val)
    """
    data_path = Path(config["data"]["source"])

    # TODO: Replace with actual data loading logic
    # For now, generate dummy data for demonstration

    n_samples = 1000
    seq_len = config["data"]["window_size"]
    n_channels = config["data"]["n_channels"]
    n_classes = config["data"]["n_classes"]

    print(f"Loading data from {data_path}")
    print(f"Input shape: ({seq_len}, {n_channels})")
    print(f"Number of classes: {n_classes}")

    # Generate dummy data (replace with actual data loading)
    x_data = np.random.randn(n_samples, seq_len, n_channels).astype(np.float32)

    if config["model"]["multi_task"]:
        # Multi-task labels
        y_classification = np.random.randint(0, n_classes, size=(n_samples,))
        y_rul = np.random.rand(n_samples, 1) * 1000  # RUL in hours

        y_data = {
            "classification": y_classification,
            "rul": y_rul,
        }
    else:
        # Single-task classification
        y_data = np.random.randint(0, n_classes, size=(n_samples,))

    # Split into train and validation
    val_split = config["train"]["validation_split"]
    n_val = int(n_samples * val_split)

    x_train, x_val = x_data[n_val:], x_data[:n_val]

    if config["model"]["multi_task"]:
        y_train = {
            "classification": y_data["classification"][n_val:],
            "rul": y_data["rul"][n_val:],
        }
        y_val = {
            "classification": y_data["classification"][:n_val],
            "rul": y_data["rul"][:n_val],
        }
    else:
        y_train, y_val = y_data[n_val:], y_data[:n_val]

    print(f"Training samples: {len(x_train)}")
    print(f"Validation samples: {len(x_val)}")

    return x_train, y_train, x_val, y_val


def create_model_from_config(config: dict) -> CNNBiLSTMV2:
    """
    Create model from configuration.

    Args:
        config: Configuration dictionary

    Returns:
        CNNBiLSTMV2 model instance
    """
    model_config = {
        "cnn_filters": config["model"]["cnn_filters"],
        "cnn_kernels": config["model"]["cnn_kernels"],
        "pool_sizes": config["model"]["pool_sizes"],
        "use_residual": config["model"]["use_residual"],
        "bilstm_units": config["model"]["bilstm_units"],
        "attention_units": config["model"]["attention_units"],
        "use_attention": config["model"]["use_attention"],
        "dropout": config["model"]["dropout"],
        "batch_norm": config["model"]["batch_norm"],
        "dense_units": config["model"]["dense_units"],
        "multi_task": config["model"]["multi_task"],
        "activation": config["model"]["activation"],
        "l2_reg": config["model"]["l2_reg"],
    }

    input_shape = (config["data"]["window_size"], config["data"]["n_channels"])
    n_classes = config["data"]["n_classes"]

    model = CNNBiLSTMV2(
        input_shape=input_shape,
        n_classes=n_classes,
        config=model_config,
    )

    print("\n" + "=" * 60)
    print("Model Architecture")
    print("=" * 60)
    model.summary()
    print("=" * 60 + "\n")

    params = model.count_parameters()
    print(f"Total parameters: {params['total']:,}")
    print(f"Trainable parameters: {params['trainable']:,}")
    print(f"Non-trainable parameters: {params['non_trainable']:,}\n")

    return model


def create_loss_from_config(config: dict):
    """
    Create loss functions from configuration.

    Args:
        config: Configuration dictionary

    Returns:
        Loss function or dictionary of loss functions
    """
    if config["model"]["multi_task"]:
        # Multi-task loss
        cls_loss_config = config["loss"]["classification"]
        rul_loss_config = config["loss"]["regression"]

        cls_loss = FocalLoss(
            alpha=cls_loss_config["alpha"],
            gamma=cls_loss_config["gamma"],
            label_smoothing=cls_loss_config.get("label_smoothing", 0.0),
        )

        rul_loss = WeightedMAELoss(
            underestimation_penalty=rul_loss_config["underestimation_penalty"],
            overestimation_penalty=rul_loss_config["overestimation_penalty"],
        )

        loss = {
            "classification": cls_loss,
            "rul": rul_loss,
        }

        loss_weights = config["loss"]["task_weights"]
    else:
        # Single-task classification
        cls_loss_config = config["loss"]["classification"]
        loss = FocalLoss(
            alpha=cls_loss_config["alpha"],
            gamma=cls_loss_config["gamma"],
        )
        loss_weights = None

    return loss, loss_weights


def create_optimizer_from_config(config: dict):
    """
    Create optimizer from configuration.

    Args:
        config: Configuration dictionary

    Returns:
        Optimizer instance
    """
    train_config = config["train"]

    if train_config["optimizer"].lower() == "adam":
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=train_config["learning_rate"],
            clipnorm=train_config.get("clipnorm", 1.0),
        )
    elif train_config["optimizer"].lower() == "adamw":
        optimizer = tf.keras.optimizers.AdamW(
            learning_rate=train_config["learning_rate"],
            clipnorm=train_config.get("clipnorm", 1.0),
        )
    else:
        raise ValueError(f"Unknown optimizer: {train_config['optimizer']}")

    return optimizer


def create_callbacks_from_config(config: dict) -> list:
    """
    Create training callbacks from configuration.

    Args:
        config: Configuration dictionary

    Returns:
        List of callbacks
    """
    callbacks = []

    # Model checkpoint
    if config["train"]["checkpoint"]["enabled"]:
        checkpoint_path = config["train"]["checkpoint"]["filepath"]
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

        callback_list = get_callbacks(
            checkpoint_path=checkpoint_path,
            monitor=config["train"]["checkpoint"]["monitor"],
            patience=config["train"]["early_stopping"]["patience"],
            lr_schedule=config["train"]["lr_schedule"]["type"],
            initial_lr=config["train"]["learning_rate"],
            verbose=1,
        )
        callbacks.extend(callback_list)

    # Additional custom callbacks can be added here

    return callbacks


def train_model(
    model: CNNBiLSTMV2,
    x_train: np.ndarray,
    y_train,
    x_val: np.ndarray,
    y_val,
    config: dict,
) -> tf.keras.callbacks.History:
    """
    Train the model.

    Args:
        model: Model instance
        x_train: Training data
        y_train: Training labels
        x_val: Validation data
        y_val: Validation labels
        config: Configuration dictionary

    Returns:
        Training history
    """
    # Create loss and optimizer
    loss, loss_weights = create_loss_from_config(config)
    optimizer = create_optimizer_from_config(config)

    # Compile model
    model.compile(
        optimizer=optimizer,
        loss=loss,
        loss_weights=loss_weights,
    )

    # Create callbacks
    callbacks = create_callbacks_from_config(config)

    # Train model
    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60 + "\n")

    history = model.fit(
        x=x_train,
        y=y_train,
        validation_data=(x_val, y_val),
        batch_size=config["train"]["batch_size"],
        epochs=config["train"]["epochs"],
        callbacks=callbacks,
        verbose=1,
    )

    print("\n" + "=" * 60)
    print("Training Completed")
    print("=" * 60 + "\n")

    return history


def evaluate_model(
    model: CNNBiLSTMV2,
    x_val: np.ndarray,
    y_val,
    config: dict,
) -> None:
    """
    Evaluate the trained model.

    Args:
        model: Trained model
        x_val: Validation data
        y_val: Validation labels
        config: Configuration dictionary
    """
    print("\n" + "=" * 60)
    print("Model Evaluation")
    print("=" * 60 + "\n")

    results = model.evaluate(x_val, y_val, verbose=1)

    print("\nEvaluation Results:")
    if isinstance(results, list):
        for metric_name, value in zip(model.model.metrics_names, results):
            print(f"  {metric_name}: {value:.4f}")
    else:
        print(f"  Loss: {results:.4f}")


def export_model(model: CNNBiLSTMV2, config: dict) -> None:
    """
    Export model for edge deployment.

    Args:
        model: Trained model
        config: Configuration dictionary
    """
    if not config["edge"]["export_tflite"]:
        return

    print("\n" + "=" * 60)
    print("Exporting Model for Edge Deployment")
    print("=" * 60 + "\n")

    output_dir = Path("experiments/models/edge")
    output_dir.mkdir(parents=True, exist_ok=True)

    tflite_path = output_dir / "model.tflite"

    # Export to TFLite
    model.export_to_tflite(
        filepath=tflite_path,
        quantize=config["edge"]["quantization"]["enabled"],
    )

    print(f"\nModel exported to: {tflite_path}")


def main():
    """Main training script."""
    # Parse arguments
    parser = argparse.ArgumentParser(description="Train CNN-BiLSTM v2 model")
    parser.add_argument(
        "--config",
        type=str,
        default="config/model_config_v2.yaml",
        help="Path to configuration file",
    )
    args = parser.parse_args()

    # Load configuration
    print("Loading configuration...")
    config = load_config(args.config)

    # Set random seed for reproducibility
    if config["reproducibility"]["deterministic"]:
        set_seed(config["reproducibility"]["seed"])
        print(f"Random seed set to {config['reproducibility']['seed']}")

    # Setup hardware
    setup_hardware(config)

    # Load data
    x_train, y_train, x_val, y_val = load_data(config)

    # Create model
    model = create_model_from_config(config)

    # Train model
    _ = train_model(model, x_train, y_train, x_val, y_val, config)

    # Evaluate model
    evaluate_model(model, x_val, y_val, config)

    # Export model
    export_model(model, config)

    print("\n" + "=" * 60)
    print("All Done! 🎉")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
