#!/usr/bin/env python
"""
Smoke test script for Phase 1.1 & 1.2
Tests model architecture and training pipeline with MLflow tracking
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.train.trainer import train_from_config  # noqa: E402
from src.utils.log import get_logger  # noqa: E402

logger = get_logger(__name__)


def main():
    """Run smoke test for Phase 1.1 & 1.2."""

    logger.info("=" * 80)
    logger.info("PHASE 1.1 & 1.2 SMOKE TEST")
    logger.info("=" * 80)
    logger.info("")
    logger.info("Testing:")
    logger.info("  - Phase 1.1: CNN-BiLSTM v2 architecture")
    logger.info("    ✓ Multi-task learning (classification + RUL)")
    logger.info("    ✓ Attention mechanism")
    logger.info("    ✓ Residual connections")
    logger.info("    ✓ Custom losses (Focal + Weighted MAE)")
    logger.info("")
    logger.info("  - Phase 1.2: Training pipeline")
    logger.info("    ✓ Data loading & preprocessing")
    logger.info("    ✓ Callbacks (EarlyStopping, Checkpoint, LR Schedule)")
    logger.info("    ✓ MLflow experiment tracking")
    logger.info("    ✓ TensorBoard logging")
    logger.info("")
    logger.info("Dataset: experiments/0.2h_dataset (small test dataset)")
    logger.info("Config: config/smoke_test_simple.yaml")
    logger.info("Epochs: 10 (quick test)")
    logger.info("=" * 80)
    logger.info("")

    # Check dataset exists
    dataset_path = Path("experiments/0.2h_dataset")
    if not dataset_path.exists():
        logger.error(f"Dataset not found: {dataset_path}")
        logger.error("Please generate test dataset first")
        sys.exit(1)

    # Check config exists
    config_path = Path("config/smoke_test_simple.yaml")
    if not config_path.exists():
        logger.error(f"Config not found: {config_path}")
        sys.exit(1)

    logger.info(f"✓ Dataset found: {dataset_path}")
    logger.info(f"✓ Config found: {config_path}")
    logger.info("")

    try:
        # Train model
        logger.info("Starting training...")
        logger.info("")

        trainer = train_from_config(config_path)

        logger.info("")
        logger.info("=" * 80)
        logger.info("✅ SMOKE TEST COMPLETED SUCCESSFULLY!")
        logger.info("=" * 80)
        logger.info("")
        logger.info("Results:")
        logger.info(
            f"  - Model trained for {len(trainer.history.history['loss'])} epochs"
        )
        logger.info(f"  - Final train loss: {trainer.history.history['loss'][-1]:.4f}")
        logger.info(
            f"  - Final val loss: {trainer.history.history['val_loss'][-1]:.4f}"
        )

        if "classification_accuracy" in trainer.history.history:
            logger.info(
                "  - Final train accuracy: "
                f"{trainer.history.history['classification_accuracy'][-1]:.4f}"
            )
            logger.info(
                "  - Final val accuracy: "
                f"{trainer.history.history['val_classification_accuracy'][-1]:.4f}"
            )

        logger.info("")
        logger.info("View results:")
        logger.info("  - MLflow UI: mlflow ui --backend-store-uri experiments/mlruns")
        logger.info("  - TensorBoard: tensorboard --logdir experiments/logs")
        logger.info("")
        logger.info("Model saved to: experiments/models/")
        logger.info("")

    except Exception as e:
        logger.error("")
        logger.error("=" * 80)
        logger.error("❌ SMOKE TEST FAILED!")
        logger.error("=" * 80)
        logger.error(f"Error: {e}")
        logger.error("")
        import traceback

        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
