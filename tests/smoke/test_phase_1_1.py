"""
Smoke test for Phase 1.1 - CNN-BiLSTM v2 Architecture.

Quick integration test to verify all components work together.
Run this to ensure the implementation is functional.

Usage:
    python tests/smoke/test_phase_1_1.py
"""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models import CNNBiLSTMV2, create_model  # noqa: E402
from src.models.callbacks import get_callbacks  # noqa: E402
from src.models.losses import FocalLoss, WeightedMAELoss  # noqa: E402


def test_model_creation():
    """Test 1: Model can be created."""
    print("Test 1: Creating model...")
    model = create_model(input_shape=(2048, 13), n_classes=25)
    assert model is not None
    assert model.model is not None
    print("✅ Model created successfully")


def test_model_compilation():
    """Test 2: Model can be compiled."""
    print("\nTest 2: Compiling model...")
    model = CNNBiLSTMV2(input_shape=(2048, 13), n_classes=25)
    model.compile()
    assert model.model.optimizer is not None
    print("✅ Model compiled successfully")


def test_model_summary():
    """Test 3: Model summary can be printed."""
    print("\nTest 3: Model summary...")
    model = CNNBiLSTMV2(input_shape=(2048, 13), n_classes=25)
    print("-" * 60)
    model.summary()
    print("-" * 60)
    params = model.count_parameters()
    print(f"Total parameters: {params['total']:,}")
    print("✅ Model summary generated")


def test_forward_pass():
    """Test 4: Forward pass works."""
    print("\nTest 4: Forward pass...")
    model = CNNBiLSTMV2(input_shape=(2048, 13), n_classes=25)

    # Create dummy input
    x = np.random.randn(4, 2048, 13).astype(np.float32)

    # Forward pass
    outputs = model.model(x, training=False)

    assert "classification" in outputs
    assert "rul" in outputs
    assert outputs["classification"].shape == (4, 25)
    assert outputs["rul"].shape == (4, 1)

    print(f"Classification output shape: {outputs['classification'].shape}")
    print(f"RUL output shape: {outputs['rul'].shape}")
    print("✅ Forward pass successful")


def test_training_loop():
    """Test 5: Training loop works."""
    print("\nTest 5: Training loop...")

    # Create model
    model = CNNBiLSTMV2(input_shape=(2048, 13), n_classes=25)

    # Compile
    model.compile()

    # Create dummy data
    x_train = np.random.randn(100, 2048, 13).astype(np.float32)
    y_train = {
        "classification": np.random.randint(0, 25, size=(100,)),
        "rul": np.random.rand(100, 1) * 1000,
    }

    x_val = np.random.randn(20, 2048, 13).astype(np.float32)
    y_val = {
        "classification": np.random.randint(0, 25, size=(20,)),
        "rul": np.random.rand(20, 1) * 1000,
    }

    # Train for 2 epochs
    print("Training for 2 epochs...")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=2,
        batch_size=16,
        verbose=1,
    )

    assert "loss" in history.history
    assert len(history.history["loss"]) == 2

    print("✅ Training loop successful")


def test_custom_losses():
    """Test 6: Custom losses work."""
    print("\nTest 6: Testing custom losses...")

    # Focal loss
    focal = FocalLoss(alpha=0.25, gamma=2.0)
    y_true = tf.constant([0, 1, 2], dtype=tf.int32)
    y_pred = tf.constant(
        [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.1, 0.7]], dtype=tf.float32
    )
    loss_value = focal(y_true, y_pred)
    assert tf.reduce_all(tf.math.is_finite(loss_value))
    print(f"  Focal loss: {loss_value.numpy():.4f} ✅")

    # Weighted MAE
    wmae = WeightedMAELoss()
    y_true_rul = tf.constant([100.0, 200.0], dtype=tf.float32)
    y_pred_rul = tf.constant([110.0, 190.0], dtype=tf.float32)
    loss_value = wmae(y_true_rul, y_pred_rul)
    assert tf.reduce_all(tf.math.is_finite(loss_value))
    print(f"  Weighted MAE: {loss_value.numpy().mean():.4f} ✅")

    print("✅ Custom losses working")


def test_callbacks(tmp_path="/tmp"):
    """Test 7: Callbacks work."""
    print("\nTest 7: Testing callbacks...")

    checkpoint_path = Path(tmp_path) / "test_model.keras"
    callbacks = get_callbacks(
        checkpoint_path=checkpoint_path,
        monitor="val_loss",
        patience=5,
        verbose=0,
    )

    assert len(callbacks) == 4
    print(f"  Created {len(callbacks)} callbacks ✅")

    print("✅ Callbacks created successfully")


def test_feature_extraction():
    """Test 8: Feature extraction works."""
    print("\nTest 8: Feature extraction...")

    model = CNNBiLSTMV2(input_shape=(2048, 13), n_classes=25)

    # Create dummy input
    x = np.random.randn(2, 2048, 13).astype(np.float32)

    # Extract features
    cnn_extractor = model.get_feature_extractor("cnn_features")
    features = cnn_extractor(x, training=False)

    print(f"  CNN features shape: {features.shape}")
    assert len(features.shape) == 3

    print("✅ Feature extraction working")


def test_uncertainty_estimation():
    """Test 9: Uncertainty estimation works."""
    print("\nTest 9: Uncertainty estimation...")

    model = CNNBiLSTMV2(
        input_shape=(2048, 13),
        n_classes=25,
        config={"dropout": 0.3},
    )
    model.compile()

    # Create dummy input
    x = np.random.randn(4, 2048, 13).astype(np.float32)

    # Get predictions with uncertainty
    results = model.predict_with_uncertainty(x, n_iterations=5)

    assert "classification_mean" in results
    assert "classification_std" in results
    assert "rul_mean" in results
    assert "rul_std" in results

    print(f"  Classification uncertainty: {results['classification_std'].mean():.4f}")
    print(f"  RUL uncertainty: {results['rul_std'].mean():.4f}")

    print("✅ Uncertainty estimation working")


def test_tflite_export(tmp_path="/tmp"):
    """Test 10: TFLite export works."""
    print("\nTest 10: TFLite export...")

    model = CNNBiLSTMV2(
        input_shape=(2048, 13),
        n_classes=25,
        config={
            "cnn_filters": [32, 64],
            "bilstm_units": 64,
        },  # Smaller for faster export
    )
    model.compile()

    # Export to TFLite
    tflite_path = Path(tmp_path) / "test_model.tflite"
    model.export_to_tflite(filepath=tflite_path, quantize=False)

    assert tflite_path.exists()
    size_kb = tflite_path.stat().st_size / 1024
    print(f"  TFLite model size: {size_kb:.2f} KB")

    print("✅ TFLite export successful")


def run_all_tests():
    """Run all smoke tests."""
    print("=" * 60)
    print("PHASE 1.1 SMOKE TEST")
    print("CNN-BiLSTM v2 Architecture")
    print("=" * 60)

    try:
        test_model_creation()
        test_model_compilation()
        test_model_summary()
        test_forward_pass()
        test_custom_losses()
        test_callbacks()
        test_feature_extraction()
        test_uncertainty_estimation()
        test_training_loop()
        test_tflite_export()

        print("\n" + "=" * 60)
        print("🎉 ALL TESTS PASSED!")
        print("=" * 60)
        print("\nPhase 1.1 implementation is working correctly.")
        print("Ready for integration with the rest of the system.\n")

        return True

    except Exception as e:
        print("\n" + "=" * 60)
        print("❌ TEST FAILED!")
        print("=" * 60)
        print(f"\nError: {e}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
