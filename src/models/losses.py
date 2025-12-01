"""
Custom loss functions for PQ-FedPredict.

This module implements specialized loss functions for multi-task learning,
including focal loss for classification and weighted combinations for
multi-objective optimization.
"""

from typing import Dict, Optional, Union

import tensorflow as tf
from tensorflow import keras


@tf.keras.utils.register_keras_serializable(package="pq_fedpredict")
class FocalLoss(keras.losses.Loss):
    """
    Focal Loss for addressing class imbalance in classification.

    Focal loss applies a modulating term to the cross entropy loss to focus
    learning on hard misclassified examples. It is particularly useful for
    handling class imbalance in predictive maintenance where failure modes
    are rare.

    The loss is defined as:
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    where p_t is the model's estimated probability for the true class.

    Reference:
        Lin et al. "Focal Loss for Dense Object Detection" (ICCV 2017)

    Args:
        alpha: Weighting factor for class balance (0 to 1)
        gamma: Focusing parameter for modulating loss (gamma >= 0)
        from_logits: Whether predictions are logits or probabilities
        label_smoothing: Amount of label smoothing (0 to 1)
        reduction: Type of reduction to apply to loss
        name: Loss function name
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        from_logits: bool = False,
        label_smoothing: float = 0.0,
        reduction: str = "sum_over_batch_size",
        name: str = "focal_loss",
    ):
        """
        Initialize Focal Loss.

        Args:
            alpha: Weighting factor for class balance
            gamma: Focusing parameter for modulating loss
            from_logits: Whether predictions are logits or probabilities
            label_smoothing: Amount of label smoothing
            reduction: Type of reduction to apply
            name: Loss function name
        """
        super().__init__(reduction=reduction, name=name)
        self.alpha = alpha
        self.gamma = gamma
        self.from_logits = from_logits
        self.label_smoothing = label_smoothing

    def call(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
    ) -> tf.Tensor:
        """
        Compute focal loss.

        Args:
            y_true: Ground truth labels
                (shape: [batch_size] or [batch_size, num_classes])
            y_pred: Predicted probabilities or logits
                (shape: [batch_size, num_classes])

        Returns:
            Focal loss value
        """
        # Convert logits to probabilities if needed
        if self.from_logits:
            y_pred = tf.nn.softmax(y_pred, axis=-1)

        # Clip predictions to prevent log(0)
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)

        # Get number of classes
        num_classes = tf.shape(y_pred)[-1]

        # Convert labels to one-hot if needed
        if len(y_true.shape) == 1 or y_true.shape[-1] == 1:
            y_true = tf.one_hot(tf.cast(y_true, tf.int32), num_classes)
            y_true = tf.reshape(y_true, tf.shape(y_pred))
        else:
            y_true = tf.cast(y_true, y_pred.dtype)

        # Apply label smoothing if specified
        if self.label_smoothing > 0:
            y_true = y_true * (1.0 - self.label_smoothing) + (
                self.label_smoothing / tf.cast(num_classes, y_true.dtype)
            )

        # Compute cross entropy
        cross_entropy = -y_true * tf.math.log(y_pred)

        # Compute focal term: (1 - p_t)^gamma
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1, keepdims=True)
        focal_term = tf.pow(1.0 - p_t, self.gamma)

        # Compute focal loss
        focal_loss = self.alpha * focal_term * cross_entropy

        # Sum over classes
        focal_loss = tf.reduce_sum(focal_loss, axis=-1)

        return focal_loss

    def get_config(self) -> Dict:
        """
        Get configuration for serialization.

        Returns:
            Configuration dictionary
        """
        config = super().get_config()
        config.update(
            {
                "alpha": self.alpha,
                "gamma": self.gamma,
                "from_logits": self.from_logits,
                "label_smoothing": self.label_smoothing,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="pq_fedpredict")
class WeightedMAELoss(keras.losses.Loss):
    """
    Weighted Mean Absolute Error for RUL (Remaining Useful Life) regression.

    This loss applies higher penalties to underestimations than overestimations,
    since predicting longer RUL than actual is more critical for maintenance.

    The loss is defined as:
        L = mean(weight * |y_true - y_pred|)

    where weight is higher when y_pred > y_true (underestimation).

    Args:
        underestimation_penalty: Weight multiplier for underestimation
        overestimation_penalty: Weight multiplier for overestimation
        reduction: Type of reduction to apply to loss
        name: Loss function name
    """

    def __init__(
        self,
        underestimation_penalty: float = 2.0,
        overestimation_penalty: float = 1.0,
        reduction: str = "sum_over_batch_size",
        name: str = "weighted_mae_loss",
    ):
        """
        Initialize Weighted MAE Loss.

        Args:
            underestimation_penalty: Weight for underestimation errors
            overestimation_penalty: Weight for overestimation errors
            reduction: Type of reduction to apply
            name: Loss function name
        """
        super().__init__(reduction=reduction, name=name)
        self.underestimation_penalty = underestimation_penalty
        self.overestimation_penalty = overestimation_penalty

    def call(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
    ) -> tf.Tensor:
        """
        Compute weighted MAE loss.

        Args:
            y_true: Ground truth RUL values
            y_pred: Predicted RUL values

        Returns:
            Weighted MAE loss value
        """
        # Compute absolute error
        error = tf.abs(y_true - y_pred)

        # Compute weight based on error direction
        # If y_pred < y_true: underestimation (more critical)
        # If y_pred > y_true: overestimation (less critical)
        weight = tf.where(
            y_pred < y_true,
            self.underestimation_penalty,
            self.overestimation_penalty,
        )

        # Apply weight to error
        weighted_error = weight * error

        return weighted_error

    def get_config(self) -> Dict:
        """
        Get configuration for serialization.

        Returns:
            Configuration dictionary
        """
        config = super().get_config()
        config.update(
            {
                "underestimation_penalty": self.underestimation_penalty,
                "overestimation_penalty": self.overestimation_penalty,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="pq_fedpredict")
class MultiTaskLoss(keras.losses.Loss):
    """
    Multi-task loss combining classification and regression objectives.

    This loss function handles models with multiple outputs (e.g., failure
    classification and RUL regression) by computing a weighted combination
    of task-specific losses.

    The combined loss is:
        L = w_cls * L_cls + w_rul * L_rul

    Args:
        classification_weight: Weight for classification loss
        regression_weight: Weight for regression loss
        classification_loss: Loss function for classification task
        regression_loss: Loss function for regression task
        adaptive_weights: Whether to learn task weights during training
        reduction: Type of reduction to apply to loss
        name: Loss function name
    """

    def __init__(
        self,
        classification_weight: float = 1.0,
        regression_weight: float = 1.0,
        classification_loss: Optional[keras.losses.Loss] = None,
        regression_loss: Optional[keras.losses.Loss] = None,
        adaptive_weights: bool = False,
        reduction: str = "sum_over_batch_size",
        name: str = "multi_task_loss",
    ):
        """
        Initialize Multi-Task Loss.

        Args:
            classification_weight: Weight for classification loss
            regression_weight: Weight for regression loss
            classification_loss: Loss function for classification
            regression_loss: Loss function for regression
            adaptive_weights: Whether to learn task weights
            reduction: Type of reduction to apply
            name: Loss function name
        """
        super().__init__(reduction=reduction, name=name)

        # Set default losses if not provided
        if classification_loss is None:
            classification_loss = FocalLoss()
        if regression_loss is None:
            regression_loss = WeightedMAELoss()

        self.classification_loss = classification_loss
        self.regression_loss = regression_loss
        self.adaptive_weights = adaptive_weights

        if adaptive_weights:
            # Initialize learnable log-variance parameters
            # Using log-variance for numerical stability
            self.log_var_cls = tf.Variable(
                0.0,
                trainable=True,
                name="log_var_classification",
            )
            self.log_var_rul = tf.Variable(
                0.0,
                trainable=True,
                name="log_var_regression",
            )
        else:
            self.classification_weight = classification_weight
            self.regression_weight = regression_weight

    def call(
        self,
        y_true: Union[tf.Tensor, Dict[str, tf.Tensor]],
        y_pred: Union[tf.Tensor, Dict[str, tf.Tensor]],
    ) -> tf.Tensor:
        """
        Compute multi-task loss.

        Args:
            y_true: Ground truth labels (dict with 'classification' and 'rul' keys)
            y_pred: Predicted values (dict with 'classification' and 'rul' keys)

        Returns:
            Combined multi-task loss value
        """
        # Extract classification and RUL components
        if isinstance(y_true, dict):
            y_true_cls = y_true["classification"]
            y_true_rul = y_true["rul"]
        else:
            # Assume concatenated format: [..., cls] + [..., rul]
            y_true_cls = y_true[..., :-1]
            y_true_rul = y_true[..., -1]

        if isinstance(y_pred, dict):
            y_pred_cls = y_pred["classification"]
            y_pred_rul = y_pred["rul"]
        else:
            # Assume concatenated format
            y_pred_cls = y_pred[..., :-1]
            y_pred_rul = y_pred[..., -1:]

        # Compute individual losses
        loss_cls = self.classification_loss(y_true_cls, y_pred_cls)
        loss_rul = self.regression_loss(y_true_rul, y_pred_rul)

        if self.adaptive_weights:
            # Use learned task-specific uncertainty for weighting
            # Based on "Multi-Task Learning Using Uncertainty to Weigh Losses"
            # Kendall et al. (CVPR 2018)
            precision_cls = tf.exp(-self.log_var_cls)
            precision_rul = tf.exp(-self.log_var_rul)

            total_loss = (
                precision_cls * loss_cls
                + self.log_var_cls
                + precision_rul * loss_rul
                + self.log_var_rul
            )
        else:
            # Use fixed weights
            total_loss = (
                self.classification_weight * loss_cls
                + self.regression_weight * loss_rul
            )

        return total_loss

    def get_config(self) -> Dict:
        """
        Get configuration for serialization.

        Returns:
            Configuration dictionary
        """
        config = super().get_config()
        config.update(
            {
                "adaptive_weights": self.adaptive_weights,
            }
        )

        if not self.adaptive_weights:
            config.update(
                {
                    "classification_weight": self.classification_weight,
                    "regression_weight": self.regression_weight,
                }
            )

        # Note: Custom loss objects need to be reconstructed separately
        return config


def get_loss(
    loss_name: str,
    **kwargs,
) -> keras.losses.Loss:
    """
    Factory function to get loss by name.

    Args:
        loss_name: Name of the loss function
        **kwargs: Additional arguments for the loss

    Returns:
        Loss function instance

    Raises:
        ValueError: If loss name is not recognized
    """
    loss_map = {
        "focal": FocalLoss,
        "focal_loss": FocalLoss,
        "weighted_mae": WeightedMAELoss,
        "weighted_mae_loss": WeightedMAELoss,
        "multi_task": MultiTaskLoss,
        "multi_task_loss": MultiTaskLoss,
    }

    loss_name_lower = loss_name.lower()

    if loss_name_lower in loss_map:
        return loss_map[loss_name_lower](**kwargs)
    else:
        # Try keras built-in losses
        try:
            return keras.losses.get(loss_name)
        except ValueError:
            raise ValueError(
                f"Unknown loss: {loss_name}. "
                f"Available custom losses: {list(loss_map.keys())}"
            )
