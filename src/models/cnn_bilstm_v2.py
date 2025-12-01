"""
Advanced CNN-BiLSTM model with multi-task learning for PQ-FedPredict.

This module implements a production-ready multi-task deep learning model
for simultaneous failure mode classification and RUL (Remaining Useful Life)
regression in CNC predictive maintenance.

Architecture features:
- Multi-head design: classification head + RUL regression head
- Attention mechanism: Temporal attention for BiLSTM outputs
- Residual connections: Skip connections in CNN blocks
- Batch normalization: After each conv layer
- Dropout: Overfitting prevention
- Custom loss: Weighted multi-task loss (focal + MAE)
- Feature extraction API: Intermediate layer outputs for XAI
"""

import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.models.base_model import BaseModel
from src.models.layers import ResidualBlock1D, TemporalAttention
from src.models.losses import FocalLoss, WeightedMAELoss


class CNNBiLSTMV2(BaseModel):
    """
    Advanced CNN-BiLSTM model with multi-task learning.

    This model combines convolutional and recurrent architectures for
    processing time-series sensor data, with separate heads for failure
    classification and RUL prediction.

    Architecture:
        Input → CNN Blocks (with residual connections)
              → BiLSTM → Temporal Attention
              → [Classification Head | RUL Regression Head]

    Args:
        input_shape: Tuple of (sequence_length, n_channels)
        n_classes: Number of failure classes (including healthy)
        config: Model configuration dictionary with following keys:
            - cnn_filters: List of filter counts for CNN layers
            - cnn_kernels: List of kernel sizes for CNN layers
            - pool_sizes: List of pooling sizes
            - use_residual: Whether to use residual connections
            - bilstm_units: Number of BiLSTM units
            - attention_units: Number of attention units
            - use_attention: Whether to use attention mechanism
            - dropout: Dropout rate
            - batch_norm: Whether to use batch normalization
            - dense_units: List of units for dense layers
            - multi_task: Whether to use multi-task learning
            - activation: Activation function name
    """

    def __init__(
        self,
        input_shape: Tuple[int, int],
        n_classes: int = 25,  # 24 failure modes + 1 healthy
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize CNN-BiLSTM v2 model.

        Args:
            input_shape: Input shape (sequence_length, n_channels)
            n_classes: Number of output classes
            config: Model configuration
        """
        super().__init__(input_shape, n_classes, config)

        # Set default configuration
        default_config = {
            "cnn_filters": [64, 128, 256],
            "cnn_kernels": [7, 5, 3],
            "pool_sizes": [2, 2, 2],
            "use_residual": True,
            "bilstm_units": 128,
            "attention_units": 128,
            "use_attention": True,
            "dropout": 0.3,
            "batch_norm": True,
            "dense_units": [256, 128],
            "multi_task": True,
            "activation": "relu",
            "l2_reg": 1e-4,
        }
        self.config = {**default_config, **self.config}

        # Build model automatically
        self.build()

    def build(self) -> keras.Model:
        """
        Build the CNN-BiLSTM v2 architecture.

        Returns:
            Compiled Keras model
        """
        # Input layer
        inputs = layers.Input(
            shape=self.input_shape,
            name="input_sensor_data",
        )

        # ==================== CNN Feature Extraction ====================
        x = inputs

        # Apply multiple CNN blocks with optional residual connections
        for i, (filters, kernel, pool) in enumerate(
            zip(
                self.config["cnn_filters"],
                self.config["cnn_kernels"],
                self.config["pool_sizes"],
            )
        ):
            if self.config["use_residual"]:
                # Use residual block
                x = ResidualBlock1D(
                    filters=filters,
                    kernel_size=kernel,
                    activation=self.config["activation"],
                    use_batch_norm=self.config["batch_norm"],
                    dropout=self.config["dropout"],
                    name=f"residual_block_{i+1}",
                )(x)
            else:
                # Standard CNN block
                x = layers.Conv1D(
                    filters,
                    kernel,
                    padding="same",
                    activation=self.config["activation"],
                    kernel_regularizer=keras.regularizers.l2(self.config["l2_reg"]),
                    name=f"conv1d_{i+1}",
                )(x)

                if self.config["batch_norm"]:
                    x = layers.BatchNormalization(name=f"bn_{i+1}")(x)

                x = layers.Dropout(self.config["dropout"], name=f"dropout_cnn_{i+1}")(x)

            # Max pooling
            x = layers.MaxPooling1D(
                pool_size=pool,
                name=f"maxpool_{i+1}",
            )(x)

        # Store CNN features for XAI
        cnn_features = x

        # ==================== BiLSTM Temporal Modeling ====================
        # Bidirectional LSTM layer
        x = layers.Bidirectional(
            layers.LSTM(
                self.config["bilstm_units"],
                return_sequences=True,  # Return full sequence for attention
                dropout=self.config["dropout"],
                recurrent_dropout=self.config["dropout"] * 0.5,
                kernel_regularizer=keras.regularizers.l2(self.config["l2_reg"]),
            ),
            name="bilstm",
        )(x)

        # Store BiLSTM features for XAI
        lstm_features = x

        # ==================== Attention Mechanism ====================
        if self.config["use_attention"]:
            # Apply temporal attention
            x, _ = TemporalAttention(
                units=self.config["attention_units"],
                return_attention_scores=True,
                dropout=self.config["dropout"],
                name="temporal_attention",
            )(x)

            # Store attention features for XAI
            attention_features = x
        else:
            # Global average pooling as fallback
            x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
            attention_features = x

        # ==================== Dense Layers ====================
        # Shared dense layers
        for i, units in enumerate(self.config["dense_units"]):
            x = layers.Dense(
                units,
                activation=self.config["activation"],
                kernel_regularizer=keras.regularizers.l2(self.config["l2_reg"]),
                name=f"dense_shared_{i+1}",
            )(x)

            if self.config["batch_norm"]:
                x = layers.BatchNormalization(name=f"bn_dense_{i+1}")(x)

            x = layers.Dropout(self.config["dropout"], name=f"dropout_dense_{i+1}")(x)

        shared_features = x

        # ==================== Multi-Task Heads ====================
        if self.config["multi_task"]:
            # Classification head
            cls_head = layers.Dense(
                128,
                activation=self.config["activation"],
                kernel_regularizer=keras.regularizers.l2(self.config["l2_reg"]),
                name="cls_head_dense",
            )(shared_features)
            cls_head = layers.Dropout(self.config["dropout"], name="cls_head_dropout")(
                cls_head
            )
            classification_output = layers.Dense(
                self.n_classes,
                activation="softmax",
                name="classification",
            )(cls_head)

            # RUL regression head
            rul_head = layers.Dense(
                64,
                activation=self.config["activation"],
                kernel_regularizer=keras.regularizers.l2(self.config["l2_reg"]),
                name="rul_head_dense",
            )(shared_features)
            rul_head = layers.Dropout(self.config["dropout"], name="rul_head_dropout")(
                rul_head
            )
            rul_output = layers.Dense(
                1,
                activation="linear",
                name="rul",
            )(rul_head)

            outputs = {
                "classification": classification_output,
                "rul": rul_output,
            }
        else:
            # Single-task classification only
            classification_output = layers.Dense(
                self.n_classes,
                activation="softmax",
                name="classification",
            )(shared_features)

            outputs = classification_output

        # ==================== Create Model ====================
        self.model = keras.Model(
            inputs=inputs,
            outputs=outputs,
            name="CNNBiLSTM_v2",
        )

        # Store intermediate layers for XAI
        self._feature_layers = {
            "cnn_features": cnn_features,
            "lstm_features": lstm_features,
            "attention_features": (
                attention_features if self.config["use_attention"] else None
            ),
            "shared_features": shared_features,
        }

        return self.model

    def compile(
        self,
        optimizer: Optional[Union[str, keras.optimizers.Optimizer]] = None,
        loss: Optional[Union[str, keras.losses.Loss, Dict[str, Any]]] = None,
        metrics: Optional[Dict[str, List]] = None,
        loss_weights: Optional[Dict[str, float]] = None,
        **kwargs,
    ) -> None:
        """
        Compile the model with appropriate losses and metrics.

        Args:
            optimizer: Optimizer instance or name
            loss: Loss function(s)
            metrics: Dictionary of metrics for each output
            loss_weights: Weights for multi-task losses
            **kwargs: Additional compile arguments
        """
        if self.model is None:
            raise ValueError("Model must be built before compilation.")

        # Set default optimizer
        if optimizer is None:
            optimizer = keras.optimizers.Adam(
                learning_rate=0.001,
                clipnorm=1.0,  # Gradient clipping
            )

        # Set default loss based on task type
        if loss is None:
            if self.config["multi_task"]:
                # Multi-task loss
                loss = {
                    "classification": FocalLoss(alpha=0.25, gamma=2.0),
                    "rul": WeightedMAELoss(
                        underestimation_penalty=2.0,
                        overestimation_penalty=1.0,
                    ),
                }
            else:
                # Single-task classification
                loss = FocalLoss(alpha=0.25, gamma=2.0)
        # Set default metrics
        if metrics is None:
            if self.config["multi_task"]:
                metrics = {
                    "classification": [
                        "accuracy",
                        # Precision/Recall için sparse_categorical_accuracy kullanıyoruz
                        keras.metrics.SparseCategoricalAccuracy(name="sparse_accuracy"),
                    ],
                    "rul": [
                        keras.metrics.MeanAbsoluteError(name="mae"),
                        keras.metrics.RootMeanSquaredError(name="rmse"),
                    ],
                }
            else:
                metrics = [
                    "accuracy",
                    keras.metrics.SparseCategoricalAccuracy(name="sparse_accuracy"),
                ]

        # Set default loss weights
        if loss_weights is None and self.config["multi_task"]:
            loss_weights = {
                "classification": 1.0,
                "rul": 0.5,  # RUL is secondary task
            }

        # Compile model
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics,
            loss_weights=loss_weights,
            **kwargs,
        )

    def get_feature_extractor(
        self,
        layer_name: str = "attention_features",
    ) -> keras.Model:
        """
        Create a feature extractor model for XAI analysis.

        Args:
            layer_name: Name of the feature layer to extract

        Returns:
            Feature extraction model

        Raises:
            ValueError: If layer name is invalid
        """
        if self.model is None:
            raise ValueError("Model must be built before creating feature extractor.")

        if layer_name not in self._feature_layers:
            raise ValueError(
                f"Invalid layer name: {layer_name}. "
                f"Available layers: {list(self._feature_layers.keys())}"
            )

        feature_output = self._feature_layers[layer_name]

        if feature_output is None:
            raise ValueError(
                f"Layer {layer_name} is not available (disabled in config)."
            )

        feature_model = keras.Model(
            inputs=self.model.input,
            outputs=feature_output,
            name=f"feature_extractor_{layer_name}",
        )

        return feature_model

    def predict_with_uncertainty(
        self,
        x: np.ndarray,
        n_iterations: int = 10,
        **kwargs,
    ) -> Dict[str, np.ndarray]:
        """
        Generate predictions with uncertainty estimates using MC Dropout.

        Args:
            x: Input data
            n_iterations: Number of forward passes
            **kwargs: Additional predict arguments

        Returns:
            Dictionary containing predictions and uncertainty estimates
        """
        if self.model is None:
            raise ValueError("Model must be built before prediction.")

        # Enable dropout at inference time (MC Dropout)
        predictions = []
        for _ in range(n_iterations):
            pred = self.model(x, training=True)  # Keep dropout active
            predictions.append(pred)

        if self.config["multi_task"]:
            # Aggregate multi-task predictions
            cls_preds = np.stack([p["classification"].numpy() for p in predictions])
            rul_preds = np.stack([p["rul"].numpy() for p in predictions])

            return {
                "classification_mean": cls_preds.mean(axis=0),
                "classification_std": cls_preds.std(axis=0),
                "rul_mean": rul_preds.mean(axis=0),
                "rul_std": rul_preds.std(axis=0),
            }
        else:
            # Single-task predictions
            cls_preds = np.stack([p.numpy() for p in predictions])

            return {
                "classification_mean": cls_preds.mean(axis=0),
                "classification_std": cls_preds.std(axis=0),
            }

    def export_to_tflite(
        self,
        filepath: Union[str, Path],
        quantize: bool = True,
        representative_dataset: Optional[callable] = None,
    ) -> None:
        """
        Export model to TensorFlow Lite format for edge deployment.
        """

        if self.model is None:
            raise ValueError("Model must be built before exporting.")

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        def _apply_quantization_settings(converter):
            # BiLSTM/LSTM için TF ops desteği gerekli
            converter.target_spec.supported_ops = [
                tf.lite.OpsSet.TFLITE_BUILTINS,  # Built-in TFLite ops
                tf.lite.OpsSet.SELECT_TF_OPS,  # TensorFlow ops (LSTM için gerekli)
            ]
            converter._experimental_lower_tensor_list_ops = (
                False  # LSTM uyumluluğu için
            )

            if quantize:
                converter.optimizations = [tf.lite.Optimize.DEFAULT]

                if representative_dataset is not None:
                    # Full integer quantization
                    converter.representative_dataset = representative_dataset
                    converter.target_spec.supported_ops = [
                        tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
                        tf.lite.OpsSet.SELECT_TF_OPS,  # INT8'de de TF ops gerekli
                    ]
                    converter.inference_input_type = tf.int8
                    converter.inference_output_type = tf.int8
            return converter

        # --- 1) Normal yol: from_keras_model ---
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
            converter = _apply_quantization_settings(converter)
            tflite_model = converter.convert()
        except Exception:
            # --- 2) Fallback: SavedModel üzerinden convert ---
            tmp_dir = tempfile.mkdtemp(prefix="pq_fedpredict_tflite_")
            try:
                # Keras 3.x: model.export() kullan SavedModel için
                # model.save() .keras uzantısı ister, export() SavedModel üretir
                self.model.export(tmp_dir)

                converter = tf.lite.TFLiteConverter.from_saved_model(tmp_dir)
                converter = _apply_quantization_settings(converter)
                tflite_model = converter.convert()
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        with open(filepath, "wb") as f:
            f.write(tflite_model)

        print(f"TFLite model saved to {filepath}")
        print(f"Model size: {len(tflite_model) / 1024:.2f} KB")

    def __repr__(self) -> str:
        """String representation of the model."""
        if self.model is None:
            return f"{self.__class__.__name__}(not built)"

        params = self.count_parameters()
        task_type = "multi-task" if self.config["multi_task"] else "classification"

        return (
            f"{self.__class__.__name__}("
            f"input_shape={self.input_shape}, "
            f"n_classes={self.n_classes}, "
            f"task={task_type}, "
            f"attention={self.config['use_attention']}, "
            f"residual={self.config['use_residual']}, "
            f"parameters={params['total']:,})"
        )


def create_model(
    input_shape: Tuple[int, int] = (2048, 13),
    n_classes: int = 25,
    config: Optional[Dict[str, Any]] = None,
) -> CNNBiLSTMV2:
    """
    Factory function to create CNN-BiLSTM v2 model.

    Args:
        input_shape: Input shape (sequence_length, n_channels)
        n_classes: Number of output classes
        config: Model configuration

    Returns:
        CNNBiLSTMV2 model instance

    Example:
        >>> model = create_model(input_shape=(2048, 13), n_classes=25)
        >>> model.compile()
        >>> model.summary()
    """
    model = CNNBiLSTMV2(
        input_shape=input_shape,
        n_classes=n_classes,
        config=config,
    )

    return model
