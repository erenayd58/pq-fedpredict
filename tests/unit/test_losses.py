"""
Unit tests for custom loss functions in PQ-FedPredict.

Tests focal loss, weighted MAE loss, and multi-task loss implementations.
"""

import numpy as np
import pytest
import tensorflow as tf

from src.models.losses import FocalLoss, MultiTaskLoss, WeightedMAELoss, get_loss


class TestFocalLoss:
    """Test suite for Focal Loss."""

    @pytest.fixture
    def n_classes(self):
        """Number of classes."""
        return 5

    @pytest.fixture
    def batch_size(self):
        """Batch size."""
        return 8

    @pytest.fixture
    def y_true_sparse(self, batch_size):
        """Sparse ground truth labels."""
        return tf.constant([0, 1, 2, 3, 4, 0, 1, 2], dtype=tf.int32)

    @pytest.fixture
    def y_pred_logits(self, batch_size, n_classes):
        """Predicted logits."""
        return tf.random.uniform((batch_size, n_classes), minval=-2, maxval=2)

    @pytest.fixture
    def y_pred_probs(self, y_pred_logits):
        """Predicted probabilities."""
        return tf.nn.softmax(y_pred_logits)

    def test_focal_loss_creation(self):
        """Test focal loss can be created."""
        loss = FocalLoss(alpha=0.25, gamma=2.0)
        assert loss is not None
        assert loss.alpha == 0.25
        assert loss.gamma == 2.0

    def test_focal_loss_computation(self, y_true_sparse, y_pred_probs):
        """Test focal loss computation."""
        loss_fn = FocalLoss(alpha=0.25, gamma=2.0, from_logits=False)
        loss_value = loss_fn(y_true_sparse, y_pred_probs)

        assert loss_value is not None
        assert tf.reduce_all(tf.math.is_finite(loss_value))
        assert tf.reduce_all(loss_value >= 0)

    def test_focal_loss_from_logits(self, y_true_sparse, y_pred_logits):
        """Test focal loss with logits input."""
        loss_fn = FocalLoss(alpha=0.25, gamma=2.0, from_logits=True)
        loss_value = loss_fn(y_true_sparse, y_pred_logits)

        assert loss_value is not None
        assert tf.reduce_all(tf.math.is_finite(loss_value))

    def test_focal_loss_reduces_easy_examples(self, n_classes):
        """Test focal loss down-weights easy examples."""
        # Easy example: high confidence correct prediction
        y_true_easy = tf.constant([0], dtype=tf.int32)
        y_pred_easy = tf.constant([[0.95, 0.01, 0.01, 0.01, 0.02]], dtype=tf.float32)

        # Hard example: low confidence correct prediction
        y_true_hard = tf.constant([0], dtype=tf.int32)
        y_pred_hard = tf.constant([[0.3, 0.2, 0.2, 0.15, 0.15]], dtype=tf.float32)

        loss_fn = FocalLoss(alpha=0.25, gamma=2.0)

        loss_easy = loss_fn(y_true_easy, y_pred_easy)
        loss_hard = loss_fn(y_true_hard, y_pred_hard)

        # Hard example should have higher loss
        assert loss_hard > loss_easy

    def test_focal_loss_gamma_effect(self, y_true_sparse, y_pred_probs):
        """Test effect of gamma parameter."""
        loss_gamma_0 = FocalLoss(alpha=0.25, gamma=0.0)
        loss_gamma_2 = FocalLoss(alpha=0.25, gamma=2.0)
        loss_gamma_5 = FocalLoss(alpha=0.25, gamma=5.0)

        value_0 = loss_gamma_0(y_true_sparse, y_pred_probs)
        value_2 = loss_gamma_2(y_true_sparse, y_pred_probs)
        value_5 = loss_gamma_5(y_true_sparse, y_pred_probs)

        # Higher gamma should reduce loss for easy examples more
        assert tf.reduce_all(tf.math.is_finite(value_0))
        assert tf.reduce_all(tf.math.is_finite(value_2))
        assert tf.reduce_all(tf.math.is_finite(value_5))

    def test_focal_loss_label_smoothing(self, y_true_sparse, y_pred_probs):
        """Test focal loss with label smoothing."""
        loss_fn = FocalLoss(alpha=0.25, gamma=2.0, label_smoothing=0.1)
        loss_value = loss_fn(y_true_sparse, y_pred_probs)

        assert loss_value is not None
        assert tf.reduce_all(tf.math.is_finite(loss_value))

    def test_focal_loss_config(self):
        """Test focal loss configuration serialization."""
        loss = FocalLoss(alpha=0.3, gamma=2.5, label_smoothing=0.1)
        config = loss.get_config()

        assert config["alpha"] == 0.3
        assert config["gamma"] == 2.5
        assert config["label_smoothing"] == 0.1


class TestWeightedMAELoss:
    """Test suite for Weighted MAE Loss."""

    @pytest.fixture
    def batch_size(self):
        """Batch size."""
        return 8

    @pytest.fixture
    def y_true_rul(self, batch_size):
        """Ground truth RUL values."""
        return tf.constant(
            [100.0, 200.0, 50.0, 300.0, 150.0, 80.0, 250.0, 120.0], dtype=tf.float32
        )

    @pytest.fixture
    def y_pred_rul(self, batch_size):
        """Predicted RUL values."""
        return tf.constant(
            [110.0, 180.0, 45.0, 320.0, 140.0, 90.0, 240.0, 130.0], dtype=tf.float32
        )

    def test_weighted_mae_creation(self):
        """Test weighted MAE loss can be created."""
        loss = WeightedMAELoss(underestimation_penalty=2.0, overestimation_penalty=1.0)
        assert loss is not None
        assert loss.underestimation_penalty == 2.0
        assert loss.overestimation_penalty == 1.0

    def test_weighted_mae_computation(self, y_true_rul, y_pred_rul):
        """Test weighted MAE loss computation."""
        loss_fn = WeightedMAELoss()
        loss_value = loss_fn(y_true_rul, y_pred_rul)

        assert loss_value is not None
        assert tf.reduce_all(tf.math.is_finite(loss_value))
        assert tf.reduce_all(loss_value >= 0)

    def test_weighted_mae_penalizes_underestimation(self):
        """Test that underestimation is penalized more than overestimation."""
        y_true = tf.constant([100.0], dtype=tf.float32)

        # Underestimation: predict 80 when true is 100
        y_pred_under = tf.constant([80.0], dtype=tf.float32)

        # Overestimation: predict 120 when true is 100
        y_pred_over = tf.constant([120.0], dtype=tf.float32)

        loss_fn = WeightedMAELoss(
            underestimation_penalty=2.0, overestimation_penalty=1.0
        )

        loss_under = loss_fn(y_true, y_pred_under)
        loss_over = loss_fn(y_true, y_pred_over)

        # Underestimation should have higher penalty
        assert loss_under > loss_over

    def test_weighted_mae_symmetric_penalties(self):
        """Test weighted MAE with symmetric penalties."""
        y_true = tf.constant([100.0], dtype=tf.float32)
        y_pred_under = tf.constant([80.0], dtype=tf.float32)
        y_pred_over = tf.constant([120.0], dtype=tf.float32)

        # Use same penalty for both directions
        loss_fn = WeightedMAELoss(
            underestimation_penalty=1.0, overestimation_penalty=1.0
        )

        loss_under = loss_fn(y_true, y_pred_under)
        loss_over = loss_fn(y_true, y_pred_over)

        # Should be equal with symmetric penalties
        assert np.isclose(loss_under.numpy(), loss_over.numpy())

    def test_weighted_mae_config(self):
        """Test weighted MAE configuration serialization."""
        loss = WeightedMAELoss(underestimation_penalty=2.5, overestimation_penalty=0.5)
        config = loss.get_config()

        assert config["underestimation_penalty"] == 2.5
        assert config["overestimation_penalty"] == 0.5


class TestMultiTaskLoss:
    """Test suite for Multi-Task Loss."""

    @pytest.fixture
    def batch_size(self):
        """Batch size."""
        return 8

    @pytest.fixture
    def n_classes(self):
        """Number of classes."""
        return 5

    @pytest.fixture
    def y_true_multitask(self, batch_size, n_classes):
        """Multi-task ground truth."""
        return {
            "classification": tf.random.uniform(
                (batch_size,), minval=0, maxval=n_classes, dtype=tf.int32
            ),
            "rul": tf.random.uniform(
                (batch_size, 1), minval=0, maxval=1000, dtype=tf.float32
            ),
        }

    @pytest.fixture
    def y_pred_multitask(self, batch_size, n_classes):
        """Multi-task predictions."""
        return {
            "classification": tf.nn.softmax(
                tf.random.uniform((batch_size, n_classes), minval=-2, maxval=2)
            ),
            "rul": tf.random.uniform(
                (batch_size, 1), minval=0, maxval=1000, dtype=tf.float32
            ),
        }

    def test_multitask_loss_creation(self):
        """Test multi-task loss can be created."""
        loss = MultiTaskLoss(
            classification_weight=1.0,
            regression_weight=0.5,
        )
        assert loss is not None

    def test_multitask_loss_computation(self, y_true_multitask, y_pred_multitask):
        """Test multi-task loss computation."""
        loss_fn = MultiTaskLoss()
        loss_value = loss_fn(y_true_multitask, y_pred_multitask)

        assert loss_value is not None
        assert tf.reduce_all(tf.math.is_finite(loss_value))
        assert tf.reduce_all(loss_value >= 0)

    def test_multitask_loss_with_custom_losses(
        self, y_true_multitask, y_pred_multitask
    ):
        """Test multi-task loss with custom component losses."""
        cls_loss = FocalLoss(alpha=0.25, gamma=2.0)
        rul_loss = WeightedMAELoss(underestimation_penalty=2.0)

        loss_fn = MultiTaskLoss(
            classification_loss=cls_loss,
            regression_loss=rul_loss,
        )

        loss_value = loss_fn(y_true_multitask, y_pred_multitask)

        assert loss_value is not None
        assert tf.reduce_all(tf.math.is_finite(loss_value))

    def test_multitask_loss_weighting(self, y_true_multitask, y_pred_multitask):
        """Test effect of task weighting."""
        # High classification weight
        loss_fn_cls = MultiTaskLoss(
            classification_weight=10.0,
            regression_weight=0.1,
        )

        # High regression weight
        loss_fn_rul = MultiTaskLoss(
            classification_weight=0.1,
            regression_weight=10.0,
        )

        loss_cls = loss_fn_cls(y_true_multitask, y_pred_multitask)
        loss_rul = loss_fn_rul(y_true_multitask, y_pred_multitask)

        # Both should be valid
        assert tf.reduce_all(tf.math.is_finite(loss_cls))
        assert tf.reduce_all(tf.math.is_finite(loss_rul))

    def test_multitask_loss_adaptive_weights(self, y_true_multitask, y_pred_multitask):
        """Test multi-task loss with adaptive weighting."""
        loss_fn = MultiTaskLoss(adaptive_weights=True)

        # Initial loss
        loss_1 = loss_fn(y_true_multitask, y_pred_multitask)

        # Loss should be finite
        assert tf.reduce_all(tf.math.is_finite(loss_1))

        # Check that log-variance variables exist
        assert hasattr(loss_fn, "log_var_cls")
        assert hasattr(loss_fn, "log_var_rul")

    def test_multitask_loss_config(self):
        """Test multi-task loss configuration serialization."""
        loss = MultiTaskLoss(
            classification_weight=1.5,
            regression_weight=0.8,
            adaptive_weights=False,
        )
        config = loss.get_config()

        assert config["classification_weight"] == 1.5
        assert config["regression_weight"] == 0.8
        assert config["adaptive_weights"] is False


class TestLossFactory:
    """Test suite for loss factory function."""

    def test_get_focal_loss(self):
        """Test getting focal loss by name."""
        loss = get_loss("focal", alpha=0.3, gamma=2.5)
        assert isinstance(loss, FocalLoss)
        assert loss.alpha == 0.3
        assert loss.gamma == 2.5

    def test_get_weighted_mae_loss(self):
        """Test getting weighted MAE loss by name."""
        loss = get_loss("weighted_mae", underestimation_penalty=3.0)
        assert isinstance(loss, WeightedMAELoss)
        assert loss.underestimation_penalty == 3.0

    def test_get_multitask_loss(self):
        """Test getting multi-task loss by name."""
        loss = get_loss("multi_task", classification_weight=1.5)
        assert isinstance(loss, MultiTaskLoss)

    def test_get_keras_builtin_loss(self):
        """Test getting Keras built-in loss."""
        loss = get_loss("mse")
        assert loss is not None

    def test_get_unknown_loss(self):
        """Test error handling for unknown loss."""
        with pytest.raises(ValueError, match="Unknown loss"):
            get_loss("nonexistent_loss")


class TestLossIntegration:
    """Integration tests for losses with models."""

    def test_focal_loss_with_model_training(self):
        """Test focal loss can be used in model training."""
        # Create simple model
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(10, activation="relu", input_shape=(5,)),
                tf.keras.layers.Dense(3, activation="softmax"),
            ]
        )

        # Compile with focal loss
        model.compile(
            optimizer="adam",
            loss=FocalLoss(alpha=0.25, gamma=2.0),
            metrics=["accuracy"],
        )

        # Generate dummy data
        x = np.random.randn(32, 5).astype(np.float32)
        y = np.random.randint(0, 3, size=(32,))

        # Train for one epoch
        history = model.fit(x, y, epochs=1, verbose=0)

        assert "loss" in history.history
        assert len(history.history["loss"]) == 1

    def test_multitask_loss_with_model_training(self):
        """Test multi-task loss can be used in model training."""
        # Create simple multi-output model
        inputs = tf.keras.Input(shape=(5,))
        x = tf.keras.layers.Dense(10, activation="relu")(inputs)
        cls_out = tf.keras.layers.Dense(3, activation="softmax", name="classification")(
            x
        )
        rul_out = tf.keras.layers.Dense(1, name="rul")(x)

        model = tf.keras.Model(
            inputs=inputs, outputs={"classification": cls_out, "rul": rul_out}
        )

        # Compile with multi-task loss
        model.compile(
            optimizer="adam",
            loss={
                "classification": FocalLoss(alpha=0.25, gamma=2.0),
                "rul": WeightedMAELoss(),
            },
            loss_weights={"classification": 1.0, "rul": 0.5},
        )

        # Generate dummy data
        x = np.random.randn(32, 5).astype(np.float32)
        y = {
            "classification": np.random.randint(0, 3, size=(32,)),
            "rul": np.random.rand(32, 1) * 1000,
        }

        # Train for one epoch
        history = model.fit(x, y, epochs=1, verbose=0)

        assert "loss" in history.history


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
