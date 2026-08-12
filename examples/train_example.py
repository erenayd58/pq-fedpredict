"""
Example: Complete training pipeline for PQ-FedPredict.

This script demonstrates how to use the comprehensive training pipeline
with all features enabled.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.train.config import TrainingConfig  # noqa: E402
from src.train.trainer import Trainer  # noqa: E402
from src.utils.log import get_logger  # noqa: E402

logger = get_logger(__name__)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(
        description="Train CNN-BiLSTM model with full pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/model_config_v2.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--dataset", type=str, help="Path to dataset (overrides config)"
    )
    parser.add_argument(
        "--epochs", type=int, help="Number of epochs (overrides config)"
    )
    parser.add_argument("--batch-size", type=int, help="Batch size (overrides config)")
    parser.add_argument("--lr", type=float, help="Learning rate (overrides config)")
    parser.add_argument(
        "--no-augmentation", action="store_true", help="Disable data augmentation"
    )
    parser.add_argument(
        "--no-mixed-precision",
        action="store_true",
        help="Disable mixed precision training",
    )
    parser.add_argument("--output-dir", type=str, help="Output directory for models")

    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("PQ-FedPredict Training Example")
    logger.info("=" * 80)

    # Load configuration
    logger.info(f"Loading configuration from: {args.config}")

    if args.config.endswith(("model_config_v2.yaml", "model_config_v2.yml")):
        config = TrainingConfig.from_yaml_config(args.config)
    else:
        config = TrainingConfig.from_file(args.config)

    # Apply command line overrides
    if args.dataset:
        config.data.dataset_path = args.dataset
        logger.info(f"Using dataset: {args.dataset}")

    if args.epochs:
        config.epochs = args.epochs
        logger.info(f"Setting epochs to: {args.epochs}")

    if args.batch_size:
        config.data.batch_size = args.batch_size
        logger.info(f"Setting batch size to: {args.batch_size}")

    if args.lr:
        config.optimizer.learning_rate = args.lr
        logger.info(f"Setting learning rate to: {args.lr}")

    if args.no_augmentation:
        config.augmentation.enabled = False
        logger.info("Data augmentation disabled")

    if args.no_mixed_precision:
        config.mixed_precision = False
        logger.info("Mixed precision training disabled")

    if args.output_dir:
        config.output_dir = args.output_dir
        logger.info(f"Output directory: {args.output_dir}")

    # Display configuration summary
    logger.info("\nConfiguration Summary:")
    logger.info(f"  Project: {config.project_name}")
    logger.info(f"  Experiment: {config.experiment_name}")
    logger.info(f"  Dataset: {config.data.dataset_path}")
    logger.info(f"  Epochs: {config.epochs}")
    logger.info(f"  Batch size: {config.data.batch_size}")
    logger.info(f"  Learning rate: {config.optimizer.learning_rate}")
    logger.info(f"  Optimizer: {config.optimizer.name}")
    logger.info(f"  Mixed precision: {config.mixed_precision}")
    logger.info(f"  Augmentation: {config.augmentation.enabled}")
    logger.info(f"  Early stopping: {config.early_stopping.enabled}")
    logger.info(f"  Checkpointing: {config.checkpoint.enabled}")
    logger.info(f"  MLflow: {config.mlflow}")
    logger.info(f"  TensorBoard: {config.tensorboard}")

    # Model configuration
    model_config = {
        "cnn_filters": [64, 128, 256],
        "cnn_kernels": [7, 5, 3],
        "pool_sizes": [2, 2, 2],
        "use_residual": True,
        "bilstm_units": 128,
        "use_attention": True,
        "attention_units": 128,
        "dropout": 0.3,
        "batch_norm": True,
        "dense_units": [256, 128],
        "multi_task": True,
        "activation": "relu",
        "l2_reg": 0.0001,
    }

    logger.info("\nModel Configuration:")
    logger.info(f"  CNN filters: {model_config['cnn_filters']}")
    logger.info(f"  CNN kernels: {model_config['cnn_kernels']}")
    logger.info(f"  BiLSTM units: {model_config['bilstm_units']}")
    logger.info(f"  Attention: {model_config['use_attention']}")
    logger.info(f"  Residual: {model_config['use_residual']}")
    logger.info(f"  Dropout: {model_config['dropout']}")
    logger.info(f"  Multi-task: {model_config['multi_task']}")

    # Create trainer
    logger.info("\nInitializing trainer...")
    trainer = Trainer(config=config)

    # Train model
    logger.info("\nStarting training...")
    try:
        history = trainer.fit(model_config=model_config)

        logger.info("\n" + "=" * 80)
        logger.info("Training completed successfully!")
        logger.info("=" * 80)

        # Print final metrics
        if hasattr(history, "history"):
            logger.info("\nFinal Metrics:")
            for metric_name in ["loss", "val_loss", "accuracy", "val_accuracy"]:
                if metric_name in history.history:
                    values = history.history[metric_name]
                    logger.info(f"  {metric_name}: {values[-1]:.4f}")

            # Print best metrics
            if "val_loss" in history.history:
                best_val_loss = min(history.history["val_loss"])
                best_epoch = history.history["val_loss"].index(best_val_loss) + 1
                logger.info("\nBest Performance:")
                logger.info(
                    f"  Best val_loss: {best_val_loss:.4f} (epoch {best_epoch})"
                )

        # Print model save location
        if config.save_final_model:
            model_path = Path(config.output_dir) / f"{config.run_name}_final.keras"
            logger.info(f"\nModel saved to: {model_path}")

        if config.checkpoint.enabled:
            logger.info(f"Best checkpoint: {config.checkpoint.filepath}")

        # Print experiment tracking info
        if config.mlflow:
            logger.info(f"\nMLflow tracking URI: {config.mlflow_uri}")
            logger.info(f"Experiment: {config.experiment_name}")
            logger.info(f"Run: {config.run_name}")

        if config.tensorboard:
            tb_dir = Path(config.log_dir) / config.run_name
            logger.info(f"\nTensorBoard logs: {tb_dir}")
            logger.info(f"View with: tensorboard --logdir {tb_dir}")

        return 0

    except KeyboardInterrupt:
        logger.warning("\nTraining interrupted by user")
        return 1

    except Exception as e:
        logger.error(f"\nTraining failed with error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
