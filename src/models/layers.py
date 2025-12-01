"""
Custom neural network layers for PQ-FedPredict.

This module implements specialized layers used in the model architecture,
particularly attention mechanisms for temporal sequence modeling.
"""

from typing import Optional, Tuple

import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package="pq_fedpredict")
class TemporalAttention(layers.Layer):
    """
    Temporal attention mechanism for sequence data.

    This layer implements a self-attention mechanism that learns to focus
    on relevant time steps in the sequence, improving the model's ability
    to capture long-range dependencies.

    The attention mechanism computes:
        attention_scores = softmax(tanh(W * h + b))
        context = sum(attention_scores * h)

    where h is the input sequence.

    Args:
        units: Dimensionality of the attention space
        return_attention_scores: Whether to return attention weights
        dropout: Dropout rate for attention weights
        name: Layer name

    Input shape:
        3D tensor with shape (batch_size, time_steps, features)

    Output shape:
        If return_attention_scores=False:
            2D tensor with shape (batch_size, features)
        If return_attention_scores=True:
            Tuple of (context_vector, attention_scores)
    """

    def __init__(
        self,
        units: int = 128,
        return_attention_scores: bool = False,
        dropout: float = 0.0,
        **kwargs,
    ):
        """
        Initialize the TemporalAttention layer.

        Args:
            units: Dimensionality of the attention space
            return_attention_scores: Whether to return attention weights
            dropout: Dropout rate for attention weights
            **kwargs: Additional layer arguments
        """
        super().__init__(**kwargs)
        self.units = units
        self.return_attention_scores = return_attention_scores
        self.dropout_rate = dropout
        self.supports_masking = True

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """
        Build layer weights.

        Args:
            input_shape: Shape of input tensor
        """
        # Attention weight matrix
        self.W = self.add_weight(
            name="attention_W",
            shape=(input_shape[-1], self.units),
            initializer="glorot_uniform",
            trainable=True,
        )

        # Attention bias
        self.b = self.add_weight(
            name="attention_b",
            shape=(self.units,),
            initializer="zeros",
            trainable=True,
        )

        # Score projection
        self.V = self.add_weight(
            name="attention_V",
            shape=(self.units, 1),
            initializer="glorot_uniform",
            trainable=True,
        )

        # Dropout layer for attention scores
        if self.dropout_rate > 0:
            self.dropout = layers.Dropout(self.dropout_rate)

        super().build(input_shape)

    def call(
        self,
        inputs: tf.Tensor,
        mask: Optional[tf.Tensor] = None,
        training: Optional[bool] = None,
    ) -> tf.Tensor:
        """
        Forward pass of the attention layer.

        Args:
            inputs: Input tensor of shape (batch_size, time_steps, features)
            mask: Optional mask tensor for padded sequences
            training: Whether in training mode

        Returns:
            Context vector or tuple of (context, attention_scores)
        """
        # Compute attention scores
        # Shape: (batch_size, time_steps, units)
        score = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)

        # Shape: (batch_size, time_steps, 1)
        attention_logits = tf.tensordot(score, self.V, axes=1)

        # Apply mask if provided
        if mask is not None:
            # Convert mask to float and expand dimensions
            mask = tf.cast(mask, dtype=tf.float32)
            mask = tf.expand_dims(mask, axis=-1)
            # Apply large negative value to masked positions
            attention_logits += (1.0 - mask) * -1e9

        # Normalize attention scores
        # Shape: (batch_size, time_steps, 1)
        attention_scores = tf.nn.softmax(attention_logits, axis=1)

        # Apply dropout to attention scores during training
        if self.dropout_rate > 0 and training:
            attention_scores = self.dropout(attention_scores, training=training)

        # Compute weighted sum (context vector)
        # Shape: (batch_size, features)
        context = tf.reduce_sum(attention_scores * inputs, axis=1)

        if self.return_attention_scores:
            # Squeeze attention scores to shape (batch_size, time_steps)
            attention_scores = tf.squeeze(attention_scores, axis=-1)
            return context, attention_scores

        return context

    def compute_mask(
        self,
        inputs: tf.Tensor,
        mask: Optional[tf.Tensor] = None,
    ) -> None:
        """
        Compute output mask (attention output is not masked).

        Args:
            inputs: Input tensor
            mask: Input mask

        Returns:
            None (output is not masked)
        """
        # Attention reduces the time dimension, so no output mask
        return None

    def get_config(self) -> dict:
        """
        Get layer configuration for serialization.

        Returns:
            Configuration dictionary
        """
        config = super().get_config()
        config.update(
            {
                "units": self.units,
                "return_attention_scores": self.return_attention_scores,
                "dropout": self.dropout_rate,
            }
        )
        return config

    @classmethod
    def from_config(cls, config: dict) -> "TemporalAttention":
        """
        Create layer from configuration.

        Args:
            config: Configuration dictionary

        Returns:
            TemporalAttention instance
        """
        return cls(**config)


@tf.keras.utils.register_keras_serializable(package="pq_fedpredict")
class ResidualBlock1D(layers.Layer):
    """
    1D Residual block with skip connections for CNN architectures.

    Implements the residual connection pattern from ResNet:
        output = activation(Conv1D(input) + input)

    Args:
        filters: Number of convolutional filters
        kernel_size: Size of the convolutional kernel
        activation: Activation function
        use_batch_norm: Whether to use batch normalization
        dropout: Dropout rate
        name: Layer name

    Input shape:
        3D tensor with shape (batch_size, time_steps, channels)

    Output shape:
        3D tensor with shape (batch_size, time_steps, filters)
    """

    def __init__(
        self,
        filters: int,
        kernel_size: int = 3,
        activation: str = "relu",
        use_batch_norm: bool = True,
        dropout: float = 0.0,
        **kwargs,
    ):
        """
        Initialize the ResidualBlock1D layer.

        Args:
            filters: Number of convolutional filters
            kernel_size: Size of the convolutional kernel
            activation: Activation function
            use_batch_norm: Whether to use batch normalization
            dropout: Dropout rate
            **kwargs: Additional layer arguments
        """
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.activation_fn = activation
        self.use_batch_norm = use_batch_norm
        self.dropout_rate = dropout

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """
        Build layer components.

        Args:
            input_shape: Shape of input tensor
        """
        # Main convolutional path
        self.conv1 = layers.Conv1D(
            self.filters,
            self.kernel_size,
            padding="same",
            use_bias=not self.use_batch_norm,
        )

        if self.use_batch_norm:
            self.bn1 = layers.BatchNormalization()

        self.activation = layers.Activation(self.activation_fn)

        self.conv2 = layers.Conv1D(
            self.filters,
            self.kernel_size,
            padding="same",
            use_bias=not self.use_batch_norm,
        )

        if self.use_batch_norm:
            self.bn2 = layers.BatchNormalization()

        # Shortcut connection
        if input_shape[-1] != self.filters:
            # Need to match dimensions
            self.shortcut = layers.Conv1D(
                self.filters,
                1,
                padding="same",
            )
        else:
            self.shortcut = None

        # Dropout
        if self.dropout_rate > 0:
            self.dropout = layers.Dropout(self.dropout_rate)

        super().build(input_shape)

    def call(
        self,
        inputs: tf.Tensor,
        training: Optional[bool] = None,
    ) -> tf.Tensor:
        """
        Forward pass of the residual block.

        Args:
            inputs: Input tensor
            training: Whether in training mode

        Returns:
            Output tensor with residual connection
        """
        # Main path
        x = self.conv1(inputs)
        if self.use_batch_norm:
            x = self.bn1(x, training=training)
        x = self.activation(x)

        if self.dropout_rate > 0 and training:
            x = self.dropout(x, training=training)

        x = self.conv2(x)
        if self.use_batch_norm:
            x = self.bn2(x, training=training)

        # Shortcut connection
        if self.shortcut is not None:
            shortcut = self.shortcut(inputs)
        else:
            shortcut = inputs

        # Add residual
        x = x + shortcut
        x = self.activation(x)

        return x

    def get_config(self) -> dict:
        """
        Get layer configuration for serialization.

        Returns:
            Configuration dictionary
        """
        config = super().get_config()
        config.update(
            {
                "filters": self.filters,
                "kernel_size": self.kernel_size,
                "activation": self.activation_fn,
                "use_batch_norm": self.use_batch_norm,
                "dropout": self.dropout_rate,
            }
        )
        return config

    @classmethod
    def from_config(cls, config: dict) -> "ResidualBlock1D":
        """
        Create layer from configuration.

        Args:
            config: Configuration dictionary

        Returns:
            ResidualBlock1D instance
        """
        return cls(**config)
