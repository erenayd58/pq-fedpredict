"""
Abstract base class for all models in PQ-FedPredict.

This module provides a common interface for model implementations,
ensuring consistency across different architectures.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow import keras


class BaseModel(ABC):
    """
    Abstract base class for all predictive maintenance models.

    This class defines the common interface that all model implementations
    must follow, including training, evaluation, prediction, and serialization.

    Attributes:
        model: The underlying Keras model instance
        config: Configuration dictionary for the model
        history: Training history from the last fit operation
        input_shape: Expected input shape (sequence_length, n_channels)
        n_classes: Number of output classes for classification
    """

    def __init__(
        self,
        input_shape: Tuple[int, int],
        n_classes: int,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the base model.

        Args:
            input_shape: Tuple of (sequence_length, n_channels)
            n_classes: Number of output classes for classification
            config: Model configuration dictionary
        """
        self.input_shape = input_shape
        self.n_classes = n_classes
        self.config = config or {}
        self.model: Optional[keras.Model] = None
        self.history: Optional[keras.callbacks.History] = None

    @abstractmethod
    def build(self) -> keras.Model:
        """
        Build and compile the model architecture.

        This method must be implemented by subclasses to define
        the specific architecture.

        Returns:
            Compiled Keras model
        """
        pass

    def compile(
        self,
        optimizer: Union[str, keras.optimizers.Optimizer] = "adam",
        loss: Union[
            str, keras.losses.Loss, Dict[str, Any]
        ] = "sparse_categorical_crossentropy",
        metrics: Optional[List[Union[str, keras.metrics.Metric]]] = None,
        **kwargs,
    ) -> None:
        """
        Compile the model with optimizer, loss, and metrics.

        Args:
            optimizer: Optimizer instance or name
            loss: Loss function instance, name, or dict for multi-output
            metrics: List of metrics to track during training
            **kwargs: Additional arguments passed to model.compile()
        """
        if self.model is None:
            raise ValueError(
                "Model must be built before compilation. Call build() first."
            )

        if metrics is None:
            metrics = ["accuracy"]

        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics,
            **kwargs,
        )

    def fit(
        self,
        x: Union[np.ndarray, tf.data.Dataset],
        y: Optional[Union[np.ndarray, Dict[str, np.ndarray]]] = None,
        validation_data: Optional[Tuple] = None,
        callbacks: Optional[List[keras.callbacks.Callback]] = None,
        **kwargs,
    ) -> keras.callbacks.History:
        """
        Train the model on the given data.

        Args:
            x: Input data (numpy array or tf.data.Dataset)
            y: Target data (numpy array or dict for multi-output)
            validation_data: Validation data tuple
            callbacks: List of Keras callbacks
            **kwargs: Additional arguments passed to model.fit()

        Returns:
            Training history object
        """
        if self.model is None:
            raise ValueError("Model must be built and compiled before training.")

        self.history = self.model.fit(
            x=x,
            y=y,
            validation_data=validation_data,
            callbacks=callbacks,
            **kwargs,
        )
        return self.history

    def predict(
        self,
        x: Union[np.ndarray, tf.data.Dataset],
        batch_size: Optional[int] = None,
        verbose: int = 0,
        **kwargs,
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        """
        Generate predictions for input samples.

        Args:
            x: Input data
            batch_size: Batch size for prediction
            verbose: Verbosity mode (0, 1, or 2)
            **kwargs: Additional arguments passed to model.predict()

        Returns:
            Predictions (numpy array or dict for multi-output)
        """
        if self.model is None:
            raise ValueError("Model must be built before prediction.")

        return self.model.predict(
            x,
            batch_size=batch_size,
            verbose=verbose,
            **kwargs,
        )

    def evaluate(
        self,
        x: Union[np.ndarray, tf.data.Dataset],
        y: Optional[Union[np.ndarray, Dict[str, np.ndarray]]] = None,
        batch_size: Optional[int] = None,
        verbose: int = 1,
        **kwargs,
    ) -> Union[float, List[float]]:
        """
        Evaluate the model on test data.

        Args:
            x: Input data
            y: Target data
            batch_size: Batch size for evaluation
            verbose: Verbosity mode
            **kwargs: Additional arguments passed to model.evaluate()

        Returns:
            Loss value(s) and metric value(s)
        """
        if self.model is None:
            raise ValueError("Model must be built before evaluation.")

        return self.model.evaluate(
            x,
            y,
            batch_size=batch_size,
            verbose=verbose,
            **kwargs,
        )

    def save(self, filepath: Union[str, Path], save_format: str = "keras") -> None:
        """
        Save the model to disk.

        Args:
            filepath: Path where to save the model
            save_format: Format for saving ('keras', 'tf', or 'h5')
        """
        if self.model is None:
            raise ValueError("Model must be built before saving.")

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        self.model.save(filepath, save_format=save_format)

    def load(
        self, filepath: Union[str, Path], custom_objects: Optional[Dict] = None
    ) -> None:
        """
        Load a model from disk.

        Args:
            filepath: Path to the saved model
            custom_objects: Dictionary of custom objects needed for loading
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")

        self.model = keras.models.load_model(filepath, custom_objects=custom_objects)

    def get_weights(self) -> List[np.ndarray]:
        """
        Get the current model weights.

        Returns:
            List of numpy arrays containing model weights
        """
        if self.model is None:
            raise ValueError("Model must be built before getting weights.")

        return self.model.get_weights()

    def set_weights(self, weights: List[np.ndarray]) -> None:
        """
        Set the model weights.

        Args:
            weights: List of numpy arrays containing model weights
        """
        if self.model is None:
            raise ValueError("Model must be built before setting weights.")

        self.model.set_weights(weights)

    def summary(self, **kwargs) -> None:
        """
        Print model architecture summary.

        Args:
            **kwargs: Additional arguments passed to model.summary()
        """
        if self.model is None:
            raise ValueError("Model must be built before showing summary.")

        self.model.summary(**kwargs)

    def count_parameters(self) -> Dict[str, int]:
        """
        Count trainable and non-trainable parameters.

        Returns:
            Dictionary with parameter counts
        """
        if self.model is None:
            raise ValueError("Model must be built before counting parameters.")

        trainable = sum([tf.size(w).numpy() for w in self.model.trainable_weights])
        non_trainable = sum(
            [tf.size(w).numpy() for w in self.model.non_trainable_weights]
        )

        return {
            "trainable": int(trainable),
            "non_trainable": int(non_trainable),
            "total": int(trainable + non_trainable),
        }

    def get_layer_output(
        self,
        layer_name: str,
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Get the output of a specific layer (useful for XAI).

        Args:
            layer_name: Name of the layer to extract
            x: Input data

        Returns:
            Layer output as numpy array
        """
        if self.model is None:
            raise ValueError("Model must be built before extracting layer outputs.")

        # Create a model that outputs the specified layer
        layer = self.model.get_layer(layer_name)
        feature_model = keras.Model(
            inputs=self.model.input,
            outputs=layer.output,
        )

        return feature_model.predict(x, verbose=0)

    def get_config(self) -> Dict[str, Any]:
        """
        Get the model configuration.

        Returns:
            Configuration dictionary
        """
        return {
            "input_shape": self.input_shape,
            "n_classes": self.n_classes,
            "config": self.config,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "BaseModel":
        """
        Create a model instance from configuration.

        Args:
            config: Configuration dictionary

        Returns:
            Model instance
        """
        return cls(
            input_shape=config["input_shape"],
            n_classes=config["n_classes"],
            config=config.get("config", {}),
        )

    def __repr__(self) -> str:
        """String representation of the model."""
        if self.model is None:
            return f"{self.__class__.__name__}(not built)"

        params = self.count_parameters()
        return (
            f"{self.__class__.__name__}("
            f"input_shape={self.input_shape}, "
            f"n_classes={self.n_classes}, "
            f"parameters={params['total']:,})"
        )
