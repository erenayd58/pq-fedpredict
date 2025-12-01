"""
Unit tests for model architectures in PQ-FedPredict.

Tests the CNN-BiLSTM v2 model architecture, including layer construction,
forward pass, multi-task outputs, and feature extraction.
"""

import numpy as np
import pytest
import tensorflow as tf

from src.models import CNNBiLSTMV2, create_model
from src.models.base_model import BaseModel


class TestCNNBiLSTMV2Architecture:
    """Test suite for CNN-BiLSTM v2 model architecture."""

    @pytest.fixture
    def input_shape(self):
        """Standard input shape for tests."""
        return (2048, 13)  # sequence_length, n_channels

    @pytest.fixture
    def n_classes(self):
        """Number of output classes."""
        return 25  # 24 failure modes + 1 healthy

    @pytest.fixture
    def batch_size(self):
        """Batch size for tests."""
        return 4

    @pytest.fixture
    def sample_input(self, batch_size, input_shape):
        """Generate sample input data."""
        return np.random.randn(batch_size, *input_shape).astype(np.float32)

    @pytest.fixture
    def sample_labels_multitask(self, batch_size, n_classes):
        """Generate sample labels for multi-task learning."""
        return {
            "classification": np.random.randint(0, n_classes, size=(batch_size,)),
            "rul": np.random.rand(batch_size, 1) * 1000,  # RUL in hours
        }

    def test_model_creation(self, input_shape, n_classes):
        """Test model can be created with default configuration."""
        model = CNNBiLSTMV2(input_shape=input_shape, n_classes=n_classes)

        assert model is not None
        assert isinstance(model, BaseModel)
        assert model.model is not None
        assert model.input_shape == input_shape
        assert model.n_classes == n_classes

    def test_factory_function(self, input_shape, n_classes):
        """Test factory function creates model correctly."""
        model = create_model(input_shape=input_shape, n_classes=n_classes)

        assert model is not None
        assert isinstance(model, CNNBiLSTMV2)
        assert model.model is not None

    def test_model_output_shapes_multitask(self, input_shape, n_classes, sample_input):
        """Test model output shapes for multi-task learning."""
        model = CNNBiLSTMV2(
            input_shape=input_shape,
            n_classes=n_classes,
            config={"multi_task": True},
        )

        outputs = model.model(sample_input, training=False)

        # Check classification output
        assert "classification" in outputs
        assert outputs["classification"].shape == (sample_input.shape[0], n_classes)
        assert tf.reduce_sum(
            outputs["classification"], axis=-1
        ).numpy() == pytest.approx(
            1.0, rel=1e-5
        )  # Softmax sums to 1

        # Check RUL output
        assert "rul" in outputs
        assert outputs["rul"].shape == (sample_input.shape[0], 1)

    def test_model_output_shapes_single_task(
        self, input_shape, n_classes, sample_input
    ):
        """Test model output shapes for single-task classification."""
        model = CNNBiLSTMV2(
            input_shape=input_shape,
            n_classes=n_classes,
            config={"multi_task": False},
        )

        outputs = model.model(sample_input, training=False)

        # Check classification output
        assert outputs.shape == (sample_input.shape[0], n_classes)
        assert tf.reduce_sum(outputs, axis=-1).numpy() == pytest.approx(1.0, rel=1e-5)

    def test_model_with_attention(self, input_shape, n_classes, sample_input):
        """Test model with attention mechanism."""
        model = CNNBiLSTMV2(
            input_shape=input_shape,
            n_classes=n_classes,
            config={"use_attention": True},
        )

        outputs = model.model(sample_input, training=False)
        assert outputs is not None

    def test_model_without_attention(self, input_shape, n_classes, sample_input):
        """Test model without attention mechanism."""
        model = CNNBiLSTMV2(
            input_shape=input_shape,
            n_classes=n_classes,
            config={"use_attention": False},
        )

        outputs = model.model(sample_input, training=False)
        assert outputs is not None

    def test_model_with_residual(self, input_shape, n_classes, sample_input):
        """Test model with residual connections."""
        model = CNNBiLSTMV2(
            input_shape=input_shape,
            n_classes=n_classes,
            config={"use_residual": True},
        )

        outputs = model.model(sample_input, training=False)
        assert outputs is not None

    def test_model_without_residual(self, input_shape, n_classes, sample_input):
        """Test model without residual connections."""
        model = CNNBiLSTMV2(
            input_shape=input_shape,
            n_classes=n_classes,
            config={"use_residual": False},
        )

        outputs = model.model(sample_input, training=False)
        assert outputs is not None

    def test_model_parameter_count(self, input_shape, n_classes):
        """Test model has reasonable number of parameters."""
        model = CNNBiLSTMV2(input_shape=input_shape, n_classes=n_classes)

        params = model.count_parameters()

        assert params["total"] > 0
        assert params["trainable"] > 0
        assert params["trainable"] <= params["total"]
        assert params["total"] < 10_000_000  # Should be < 10M parameters

    def test_model_summary(self, input_shape, n_classes, capsys):
        """Test model summary can be printed."""
        model = CNNBiLSTMV2(input_shape=input_shape, n_classes=n_classes)

        model.summary()
        captured = capsys.readouterr()

        assert "CNNBiLSTM_v2" in captured.out
        assert "Total params" in captured.out

    def test_feature_extraction_layers(self, input_shape, n_classes):
        """Test feature extraction for XAI."""
        model = CNNBiLSTMV2(input_shape=input_shape, n_classes=n_classes)

        # Check feature layers exist
        assert hasattr(model, "_feature_layers")
        assert "cnn_features" in model._feature_layers
        assert "lstm_features" in model._feature_layers
        assert "attention_features" in model._feature_layers
        assert "shared_features" in model._feature_layers

    def test_get_feature_extractor(self, input_shape, n_classes, sample_input):
        """Test creating feature extractor model."""
        model = CNNBiLSTMV2(input_shape=input_shape, n_classes=n_classes)

        # Extract CNN features
        feature_model = model.get_feature_extractor("cnn_features")
        features = feature_model(sample_input, training=False)

        assert features is not None
        assert len(features.shape) == 3  # (batch, time, features)

    def test_get_feature_extractor_invalid_layer(self, input_shape, n_classes):
        """Test error handling for invalid layer name."""
        model = CNNBiLSTMV2(input_shape=input_shape, n_classes=n_classes)

        with pytest.raises(ValueError, match="Invalid layer name"):
            model.get_feature_extractor("nonexistent_layer")

    def test_model_training_mode(self, input_shape, n_classes, sample_input):
        """Test model behaves differently in training vs inference."""
        model = CNNBiLSTMV2(
            input_shape=input_shape,
            n_classes=n_classes,
            config={"dropout": 0.5},
        )

        # Get outputs in training mode
        out_train1 = model.model(sample_input, training=True)
        out_train2 = model.model(sample_input, training=True)

        # Get outputs in inference mode
        out_infer1 = model.model(sample_input, training=False)
        out_infer2 = model.model(sample_input, training=False)

        # Training mode should give different results due to dropout
        if model.config["multi_task"]:
            assert not np.allclose(
                out_train1["classification"].numpy(),
                out_train2["classification"].numpy(),
            )
            # Inference mode should be deterministic
            assert np.allclose(
                out_infer1["classification"].numpy(),
                out_infer2["classification"].numpy(),
            )
        else:
            assert not np.allclose(out_train1.numpy(), out_train2.numpy())
            assert np.allclose(out_infer1.numpy(), out_infer2.numpy())

    def test_model_different_input_channels(self):
        """Test model works with different number of input channels."""
        test_cases = [(2048, 1), (2048, 5), (2048, 13), (2048, 20)]

        for input_shape in test_cases:
            model = CNNBiLSTMV2(input_shape=input_shape, n_classes=25)
            sample = np.random.randn(2, *input_shape).astype(np.float32)
            outputs = model.model(sample, training=False)
            assert outputs is not None

    def test_model_different_sequence_lengths(self):
        """Test model works with different sequence lengths."""
        test_cases = [(512, 13), (1024, 13), (2048, 13), (4096, 13)]

        for input_shape in test_cases:
            model = CNNBiLSTMV2(input_shape=input_shape, n_classes=25)
            sample = np.random.randn(2, *input_shape).astype(np.float32)
            outputs = model.model(sample, training=False)
            assert outputs is not None

    def test_model_repr(self, input_shape, n_classes):
        """Test model string representation."""
        model = CNNBiLSTMV2(input_shape=input_shape, n_classes=n_classes)

        repr_str = repr(model)

        assert "CNNBiLSTMV2" in repr_str
        assert str(input_shape) in repr_str
        assert str(n_classes) in repr_str
        assert "parameters=" in repr_str

    def test_model_custom_config(self, input_shape, n_classes):
        """Test model with custom configuration."""
        custom_config = {
            "cnn_filters": [32, 64],
            "cnn_kernels": [5, 3],
            "pool_sizes": [2, 2],
            "bilstm_units": 64,
            "attention_units": 64,
            "dropout": 0.2,
            "dense_units": [128],
        }

        model = CNNBiLSTMV2(
            input_shape=input_shape,
            n_classes=n_classes,
            config=custom_config,
        )

        assert model is not None
        assert model.config["cnn_filters"] == [32, 64]
        assert model.config["bilstm_units"] == 64

    def test_predict_with_uncertainty(self, input_shape, n_classes, sample_input):
        """Test uncertainty estimation using MC Dropout."""
        model = CNNBiLSTMV2(
            input_shape=input_shape,
            n_classes=n_classes,
            config={"dropout": 0.3},
        )

        results = model.predict_with_uncertainty(sample_input, n_iterations=5)

        # Check multi-task outputs
        assert "classification_mean" in results
        assert "classification_std" in results
        assert "rul_mean" in results
        assert "rul_std" in results

        # Check shapes
        assert results["classification_mean"].shape == (
            sample_input.shape[0],
            n_classes,
        )
        assert results["classification_std"].shape == (sample_input.shape[0], n_classes)
        assert results["rul_mean"].shape == (sample_input.shape[0], 1)
        assert results["rul_std"].shape == (sample_input.shape[0], 1)

        # Check uncertainty is positive
        assert np.all(results["classification_std"] >= 0)
        assert np.all(results["rul_std"] >= 0)


class TestModelBaseClass:
    """Test suite for BaseModel abstract class."""

    @pytest.fixture
    def simple_model(self):
        """Create a simple model for testing base class methods."""
        return CNNBiLSTMV2(input_shape=(2048, 13), n_classes=25)

    def test_get_set_weights(self, simple_model):
        """Test getting and setting model weights."""
        weights = simple_model.get_weights()

        assert isinstance(weights, list)
        assert len(weights) > 0

        # Modify and restore weights
        original_weights = [w.copy() for w in weights]
        simple_model.set_weights(original_weights)

        restored_weights = simple_model.get_weights()
        for orig, restored in zip(original_weights, restored_weights):
            assert np.allclose(orig, restored)

    def test_save_load_model(self, simple_model, tmp_path):
        """Test saving and loading model."""
        model_path = tmp_path / "test_model.keras"

        # Save model
        simple_model.save(model_path)
        assert model_path.exists()

        # Load model
        loaded_model = CNNBiLSTMV2(input_shape=(2048, 13), n_classes=25)
        loaded_model.load(model_path)

        assert loaded_model.model is not None

    def test_get_config(self, simple_model):
        """Test getting model configuration."""
        config = simple_model.get_config()

        assert "input_shape" in config
        assert "n_classes" in config
        assert "config" in config
        assert config["input_shape"] == (2048, 13)
        assert config["n_classes"] == 25


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
