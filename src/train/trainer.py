"""
Production-grade training orchestrator for PQ-FedPredict.

This module provides a comprehensive training pipeline with:
- Mixed precision training
- Learning rate scheduling
- Early stopping and checkpointing
- Data augmentation
- Class balancing
- MLflow experiment tracking
- TensorBoard logging
- Gradient clipping
- Multi-task learning support
"""

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import mlflow
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks as keras_callbacks
from tensorflow.keras import mixed_precision

from src.models.base_model import BaseModel
from src.models.callbacks import MetricsLogger, TimeHistory
from src.models.cnn_bilstm_v2 import CNNBiLSTMV2
from src.models.losses import FocalLoss, WeightedMAELoss
from src.train.augmentation import create_augmenter_from_config
from src.train.config import TrainingConfig
from src.train.data_loader import create_data_loader
from src.utils.log import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


class Trainer:
    """
    Main training orchestrator for CNN-BiLSTM models.

    Handles complete training lifecycle including:
    - Data loading and preprocessing
    - Model initialization
    - Training loop with callbacks
    - Evaluation and metrics
    - Experiment tracking (MLflow)
    - Model checkpointing

    Args:
        config: Training configuration
        model: Pre-initialized model (optional)
        resume_from: Path to checkpoint to resume from (optional)
    """

    def __init__(
        self,
        config: TrainingConfig,
        model: Optional[BaseModel] = None,
        resume_from: Optional[Union[str, Path]] = None,
    ):
        """Initialize trainer."""
        self.config = config
        self.model = model
        self.resume_from = resume_from

        # Set random seeds
        set_seed(config.seed)

        # Configure hardware
        self._configure_hardware()

        # Initialize tracking
        self._setup_logging()

        # Data loaders (initialized during fit)
        self.data_loader = None
        self.augmenter = None

        # Training history
        self.history = None
        self.best_metrics = {}

        logger.info(f"Initialized Trainer: {config.experiment_name}")
        logger.info(f"  Project: {config.project_name}")
        logger.info(f"  Epochs: {config.epochs}")
        logger.info(f"  Batch size: {config.data.batch_size}")
        logger.info(f"  Mixed precision: {config.mixed_precision}")

    def _configure_hardware(self) -> None:
        """Configure hardware and TensorFlow settings."""
        # GPU memory growth
        if self.config.gpu_memory_growth:
            gpus = tf.config.list_physical_devices("GPU")
            if gpus:
                try:
                    for gpu in gpus:
                        tf.config.experimental.set_memory_growth(gpu, True)
                    logger.info(f"Enabled GPU memory growth for {len(gpus)} GPU(s)")
                except RuntimeError as e:
                    logger.warning(f"Could not set GPU memory growth: {e}")

        # Mixed precision
        if self.config.mixed_precision:
            policy = mixed_precision.Policy("mixed_float16")
            mixed_precision.set_global_policy(policy)
            logger.info("Enabled mixed precision training (float16)")

        # Determinism
        if self.config.deterministic:
            os.environ["TF_DETERMINISTIC_OPS"] = "1"
            os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
            logger.info("Enabled deterministic operations")

    def _setup_logging(self) -> None:
        """Setup experiment tracking (MLflow, TensorBoard)."""
        # MLflow
        if self.config.mlflow:
            mlflow.set_tracking_uri(self.config.mlflow_uri)
            mlflow.set_experiment(self.config.experiment_name)
            logger.info(f"MLflow tracking: {self.config.mlflow_uri}")

        # TensorBoard
        if self.config.tensorboard:
            log_dir = Path(self.config.log_dir) / self.config.run_name
            log_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"TensorBoard logs: {log_dir}")

    def _create_model(
        self, input_shape: Tuple[int, int], n_classes: int, model_config: Dict[str, Any]
    ) -> BaseModel:
        """
        Create model instance.

        Args:
            input_shape: Input shape (seq_len, n_channels)
            n_classes: Number of output classes
            model_config: Model configuration

        Returns:
            Model instance
        """
        logger.info(f"Creating model: input_shape={input_shape}, n_classes={n_classes}")

        model = CNNBiLSTMV2(
            input_shape=input_shape,
            n_classes=n_classes,
            config=model_config,
        )

        return model

    def _create_loss(
        self, model_config: Optional[Dict[str, Any]] = None
    ) -> Union[tf.keras.losses.Loss, Dict[str, tf.keras.losses.Loss]]:
        """
        Create loss function(s) from configuration.

        Args:
            model_config: Model configuration (to check if multi-task)

        Returns:
            Loss function or dict of loss functions for multi-task
        """
        loss_config = self.config.loss

        # Classification loss
        if loss_config.classification_type == "focal":
            classification_loss = FocalLoss(
                alpha=loss_config.focal_alpha,
                gamma=loss_config.focal_gamma,
            )
        elif loss_config.classification_type == "categorical_crossentropy":
            classification_loss = keras.losses.CategoricalCrossentropy(
                label_smoothing=loss_config.label_smoothing
            )
        else:
            raise ValueError(
                f"Unknown classification loss: {loss_config.classification_type}"
            )

        # Check if multi-task (from model config or model instance)
        is_multi_task = False
        if model_config and "multi_task" in model_config:
            is_multi_task = model_config["multi_task"]
        elif hasattr(self.model, "multi_task"):
            is_multi_task = self.model.multi_task
        elif hasattr(self.model, "config") and "multi_task" in self.model.config:
            is_multi_task = self.model.config["multi_task"]

        if is_multi_task:
            # Regression loss (RUL)
            if loss_config.regression_type == "weighted_mae":
                regression_loss = WeightedMAELoss(
                    underestimation_penalty=loss_config.underestimation_penalty,
                    overestimation_penalty=loss_config.overestimation_penalty,
                )
            elif loss_config.regression_type == "mse":
                regression_loss = keras.losses.MeanSquaredError()
            elif loss_config.regression_type == "huber":
                regression_loss = keras.losses.Huber(delta=loss_config.huber_delta)
            else:
                raise ValueError(
                    f"Unknown regression loss: {loss_config.regression_type}"
                )

            # Multi-task loss
            loss = {
                "classification": classification_loss,
                "rul": regression_loss,
            }

            loss_weights = {
                "classification": loss_config.classification_weight,
                "rul": loss_config.rul_weight,
            }

            logger.info(
                "Using multi-task loss: "
                f"classification={classification_loss.__class__.__name__}, "
                f"rul={regression_loss.__class__.__name__}"
            )
            logger.info(f"Loss weights: {loss_weights}")

            return loss, loss_weights
        else:
            logger.info(
                f"Using single-task loss: {classification_loss.__class__.__name__}"
            )
            return classification_loss, None

    def _create_optimizer(self) -> tf.keras.optimizers.Optimizer:
        """
        Create optimizer from configuration.

        Returns:
            Optimizer instance
        """
        opt_config = self.config.optimizer

        if opt_config.name.lower() == "adam":
            optimizer = keras.optimizers.Adam(
                learning_rate=opt_config.learning_rate,
                beta_1=opt_config.beta_1,
                beta_2=opt_config.beta_2,
                epsilon=opt_config.epsilon,
                clipnorm=opt_config.clipnorm,
                clipvalue=opt_config.clipvalue,
            )
        elif opt_config.name.lower() == "adamw":
            optimizer = keras.optimizers.AdamW(
                learning_rate=opt_config.learning_rate,
                weight_decay=opt_config.weight_decay,
                beta_1=opt_config.beta_1,
                beta_2=opt_config.beta_2,
                epsilon=opt_config.epsilon,
                clipnorm=opt_config.clipnorm,
                clipvalue=opt_config.clipvalue,
            )
        elif opt_config.name.lower() == "sgd":
            optimizer = keras.optimizers.SGD(
                learning_rate=opt_config.learning_rate,
                momentum=opt_config.momentum,
                clipnorm=opt_config.clipnorm,
                clipvalue=opt_config.clipvalue,
            )
        elif opt_config.name.lower() == "rmsprop":
            optimizer = keras.optimizers.RMSprop(
                learning_rate=opt_config.learning_rate,
                momentum=opt_config.momentum,
                epsilon=opt_config.epsilon,
                clipnorm=opt_config.clipnorm,
                clipvalue=opt_config.clipvalue,
            )
        else:
            raise ValueError(f"Unknown optimizer: {opt_config.name}")

        logger.info(
            f"Created optimizer: {optimizer.__class__.__name__} "
            f"(lr={opt_config.learning_rate})"
        )

        return optimizer

    def _create_metrics(self) -> List[tf.keras.metrics.Metric]:
        """
        Create metrics for training.

        Returns:
            List of metrics
        """
        metrics = [
            keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ]

        return metrics

    def _create_callbacks(
        self, class_weights: Optional[Dict[int, float]] = None
    ) -> List[keras_callbacks.Callback]:
        """
        Create training callbacks.

        Args:
            class_weights: Class weights for imbalanced data

        Returns:
            List of callbacks
        """
        callbacks = []

        # TensorBoard
        if self.config.tensorboard:
            log_dir = Path(self.config.log_dir) / self.config.run_name
            tensorboard_callback = keras_callbacks.TensorBoard(
                log_dir=str(log_dir),
                histogram_freq=1,
                write_graph=True,
                update_freq="epoch",
                profile_batch=self.config.profile_batch or 0,
            )
            callbacks.append(tensorboard_callback)
            logger.info(f"Added TensorBoard callback: {log_dir}")

        # Early stopping
        if self.config.early_stopping.enabled:
            early_stopping = keras_callbacks.EarlyStopping(
                monitor=self.config.early_stopping.monitor,
                patience=self.config.early_stopping.patience,
                min_delta=self.config.early_stopping.min_delta,
                mode=self.config.early_stopping.mode,
                restore_best_weights=self.config.early_stopping.restore_best_weights,
                baseline=self.config.early_stopping.baseline,
                verbose=1,
            )
            callbacks.append(early_stopping)
            logger.info(
                "Added early stopping: "
                f"monitor={self.config.early_stopping.monitor}, "
                f"patience={self.config.early_stopping.patience}"
            )

        # Model checkpoint
        if self.config.checkpoint.enabled:
            checkpoint_path = Path(self.config.checkpoint.filepath)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

            model_checkpoint = keras_callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor=self.config.checkpoint.monitor,
                save_best_only=self.config.checkpoint.save_best_only,
                save_weights_only=self.config.checkpoint.save_weights_only,
                mode=self.config.checkpoint.mode,
                verbose=1,
            )
            callbacks.append(model_checkpoint)
            logger.info(f"Added model checkpoint: {checkpoint_path}")

        # Learning rate schedule
        if self.config.lr_schedule.type:
            lr_schedule = self._create_lr_schedule()
            callbacks.append(lr_schedule)

        # Time tracking
        time_callback = TimeHistory()
        callbacks.append(time_callback)

        # Custom metrics logger for MLflow
        if self.config.mlflow:
            metrics_logger = MetricsLogger(log_frequency=self.config.log_frequency)
            callbacks.append(metrics_logger)

        return callbacks

    def _create_lr_schedule(self) -> keras_callbacks.Callback:
        """Create learning rate schedule callback."""
        lr_config = self.config.lr_schedule

        if lr_config.type == "reduce_on_plateau":
            schedule = keras_callbacks.ReduceLROnPlateau(
                monitor=lr_config.monitor,
                factor=lr_config.factor,
                patience=lr_config.patience,
                min_delta=lr_config.min_delta,
                min_lr=lr_config.min_lr,
                verbose=1,
            )
            logger.info(
                "Added ReduceLROnPlateau: "
                f"monitor={lr_config.monitor}, factor={lr_config.factor}"
            )

        elif lr_config.type == "step":

            def step_decay(epoch):
                initial_lr = self.config.optimizer.learning_rate
                drop = lr_config.decay_rate
                epochs_drop = lr_config.decay_steps
                lr = initial_lr * (drop ** (epoch // epochs_drop))
                return max(lr, lr_config.min_lr)

            schedule = keras_callbacks.LearningRateScheduler(step_decay, verbose=1)
            logger.info("Added step decay LR schedule")

        elif lr_config.type == "exponential":

            def exponential_decay(epoch):
                initial_lr = self.config.optimizer.learning_rate
                k = 0.1
                lr = initial_lr * np.exp(-k * epoch)
                return max(lr, lr_config.min_lr)

            schedule = keras_callbacks.LearningRateScheduler(
                exponential_decay, verbose=1
            )
            logger.info("Added exponential decay LR schedule")

        elif lr_config.type == "cosine":

            def cosine_decay(epoch):
                initial_lr = self.config.optimizer.learning_rate
                cosine = np.cos(np.pi * epoch / lr_config.t_max)
                lr = (
                    lr_config.eta_min
                    + (initial_lr - lr_config.eta_min) * (1 + cosine) / 2
                )
                return lr

            schedule = keras_callbacks.LearningRateScheduler(cosine_decay, verbose=1)
            logger.info("Added cosine annealing LR schedule")

        else:
            raise ValueError(f"Unknown LR schedule type: {lr_config.type}")

        return schedule

    def fit(
        self,
        model_config: Optional[Dict[str, Any]] = None,
        dataset_path: Optional[Union[str, Path]] = None,
    ) -> keras.callbacks.History:
        """
        Train the model.

        Args:
            model_config: Model configuration (overrides config if provided)
            dataset_path: Path to dataset (overrides config if provided)

        Returns:
            Training history
        """
        start_time = time.time()

        # Override dataset path if provided
        if dataset_path:
            self.config.data.dataset_path = str(dataset_path)

        logger.info("=" * 80)
        logger.info(f"Starting training: {self.config.run_name}")
        logger.info("=" * 80)

        # Load data
        logger.info("Loading data...")
        self.data_loader = create_data_loader(
            dataset_path=self.config.data.dataset_path,
            batch_size=self.config.data.batch_size,
            seed=self.config.seed,
            cache=self.config.data.cache,
            prefetch_size=self.config.data.prefetch_size,
        )

        (
            (X_train, y_train, rul_train),
            (X_val, y_val, rul_val),
            (X_test, y_test, rul_test),
        ) = self.data_loader.load_all_data(
            validation_split=self.config.data.validation_split,
            test_split=self.config.data.test_split,
            stratify=(self.config.data.split_method == "stratified"),
        )

        logger.info(
            f"Data loaded: train={X_train.shape}, "
            f"val={X_val.shape}, test={X_test.shape}"
        )

        # Get data info
        input_shape = (X_train.shape[1], X_train.shape[2])  # (seq_len, n_channels)

        # Determine number of classes
        if len(y_train.shape) == 1:
            n_classes = len(np.unique(y_train))
            # Convert to categorical
            y_train = keras.utils.to_categorical(y_train, num_classes=n_classes)
            y_val = keras.utils.to_categorical(y_val, num_classes=n_classes)
            y_test = keras.utils.to_categorical(y_test, num_classes=n_classes)
        else:
            n_classes = y_train.shape[-1]

        logger.info(f"Input shape: {input_shape}, Classes: {n_classes}")

        # Create or load model
        if self.model is None:
            self.model = self._create_model(input_shape, n_classes, model_config or {})

        # Resume from checkpoint if specified
        if self.resume_from:
            logger.info(f"Resuming from checkpoint: {self.resume_from}")
            self.model.model.load_weights(self.resume_from)

        # Determine if multi-task (needed for loss and datasets)
        is_multi_task = False
        if model_config and "multi_task" in model_config:
            is_multi_task = model_config["multi_task"]
        elif hasattr(self.model, "multi_task"):
            is_multi_task = self.model.multi_task
        elif hasattr(self.model, "config") and "multi_task" in self.model.config:
            is_multi_task = self.model.config["multi_task"]

        # Create loss, optimizer, metrics (pass model_config to know if multi-task)
        loss, loss_weights = self._create_loss(model_config or {})
        optimizer = self._create_optimizer()
        metrics = self._create_metrics()

        # Compile model
        logger.info("Compiling model...")
        if loss_weights:
            self.model.compile(
                optimizer=optimizer,
                loss=loss,
                loss_weights=loss_weights,
                metrics={"classification": metrics},
            )
        else:
            self.model.compile(
                optimizer=optimizer,
                loss=loss,
                metrics=metrics,
            )

        # Compute class weights if needed (only for single-task models)
        class_weights = None
        if self.config.data.class_weight and not is_multi_task:
            class_weights = self.data_loader.compute_class_weights(
                np.argmax(y_train, axis=-1)
            )

        # Create augmenter if enabled
        if self.config.augmentation.enabled:
            self.augmenter = create_augmenter_from_config(
                self.config.augmentation.to_dict()
            )
            logger.info("Data augmentation enabled")

        # Create TF datasets (use RUL only for multi-task models)
        train_dataset = self.data_loader.create_tf_dataset(
            X_train,
            y_train,
            rul_train if is_multi_task else None,
            shuffle=self.config.data.shuffle,
            augment_fn=(
                self.augmenter.create_tf_augmentation() if self.augmenter else None
            ),
        )

        val_dataset = self.data_loader.create_tf_dataset(
            X_val,
            y_val,
            rul_val if is_multi_task else None,
            shuffle=False,
            augment_fn=None,
        )

        # Create callbacks
        callbacks = self._create_callbacks(class_weights)

        # Start MLflow run
        if self.config.mlflow:
            mlflow.start_run(run_name=self.config.run_name)

            # Log parameters
            mlflow.log_params(
                {
                    "model_type": self.model.__class__.__name__,
                    "input_shape": input_shape,
                    "n_classes": n_classes,
                    "batch_size": self.config.data.batch_size,
                    "epochs": self.config.epochs,
                    "optimizer": self.config.optimizer.name,
                    "learning_rate": self.config.optimizer.learning_rate,
                    "mixed_precision": self.config.mixed_precision,
                    "augmentation": self.config.augmentation.enabled,
                    "train_samples": len(X_train),
                    "val_samples": len(X_val),
                    "test_samples": len(X_test),
                }
            )

            # Log configuration
            config_path = (
                Path(self.config.output_dir) / f"{self.config.run_name}_config.yaml"
            )
            self.config.save(config_path)
            mlflow.log_artifact(str(config_path))

        try:
            # Train model
            logger.info("Starting training loop...")
            logger.info(f"  Epochs: {self.config.epochs}")
            logger.info(f"  Batch size: {self.config.data.batch_size}")
            logger.info(f"  Steps per epoch: {len(train_dataset)}")

            self.history = self.model.fit(
                train_dataset,
                validation_data=val_dataset,
                epochs=self.config.epochs,
                initial_epoch=self.config.initial_epoch,
                callbacks=callbacks,
                class_weight=class_weights,
                verbose=2,
            )

            # Training completed
            training_time = time.time() - start_time
            logger.info("=" * 80)
            logger.info(
                f"Training completed in {training_time:.2f}s "
                f"({training_time / 60:.2f}min)"
            )
            logger.info("=" * 80)

            # Save final model
            if self.config.save_final_model:
                model_path = (
                    Path(self.config.output_dir) / f"{self.config.run_name}_final.keras"
                )
                model_path.parent.mkdir(parents=True, exist_ok=True)
                self.model.save(str(model_path))
                logger.info(f"Saved final model: {model_path}")

                if self.config.mlflow:
                    mlflow.log_artifact(str(model_path))

            # Evaluate on test set
            logger.info("Evaluating on test set...")
            test_dataset = self.data_loader.create_tf_dataset(
                X_test, y_test, rul_test if is_multi_task else None, shuffle=False
            )
            test_results = self.model.evaluate(test_dataset, verbose=0)

            if isinstance(test_results, list):
                test_loss = test_results[0]
                test_metrics_count = len(test_results) - 1
            else:
                test_loss = test_results
                test_metrics_count = 0

            logger.info(f"Test loss: {test_loss:.4f}")
            logger.debug(f"Test metrics returned: {test_metrics_count}")

            if self.config.mlflow:
                mlflow.log_metric("test_loss", test_loss)
                mlflow.log_metric("training_time_sec", training_time)

                # Log best metrics
                if hasattr(self.history, "history"):
                    val_loss_history = self.history.history.get("val_loss", [])
                    if val_loss_history:
                        best_val_loss = min(val_loss_history)
                        best_epoch = val_loss_history.index(best_val_loss) + 1
                        mlflow.log_metric("best_val_loss", best_val_loss)
                        mlflow.log_metric("best_epoch", best_epoch)

            return self.history

        finally:
            if self.config.mlflow and mlflow.active_run():
                mlflow.end_run()

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        rul: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Evaluate model on given data.

        Args:
            X: Input data
            y: Labels
            rul: RUL labels (optional)

        Returns:
            Dictionary of metrics
        """
        if self.model is None:
            raise ValueError("Model not initialized. Call fit() first.")

        dataset = self.data_loader.create_tf_dataset(X, y, rul, shuffle=False)
        results = self.model.evaluate(dataset, verbose=0)

        # Parse results
        metrics = {}
        if isinstance(results, list):
            metrics["loss"] = results[0]
            # Add other metrics based on model.metrics_names
        else:
            metrics["loss"] = results

        return metrics

    def predict(
        self, X: np.ndarray
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Make predictions on new data.

        Args:
            X: Input data (n_samples, seq_len, n_channels)

        Returns:
            Predictions (class probabilities or (class_probs, rul))
        """
        if self.model is None:
            raise ValueError("Model not initialized. Call fit() first.")

        return self.model.predict(X, verbose=0)


def train_from_config(config_path: Union[str, Path], **kwargs) -> Trainer:
    """
    Train model from configuration file.

    Args:
        config_path: Path to configuration file (YAML or JSON)
        **kwargs: Additional arguments to override config

    Returns:
        Trained Trainer instance
    """
    # Load configuration
    if str(config_path).endswith(("model_config_v2.yaml", "model_config_v2.yml")):
        config = TrainingConfig.from_yaml_config(config_path)
    else:
        config = TrainingConfig.from_file(config_path)

    # Override with kwargs
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)

    # Create trainer
    trainer = Trainer(config=config)

    # Train
    trainer.fit()

    return trainer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train CNN-BiLSTM model")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument(
        "--dataset", type=str, help="Path to dataset (overrides config)"
    )
    parser.add_argument(
        "--epochs", type=int, help="Number of epochs (overrides config)"
    )
    parser.add_argument("--batch-size", type=int, help="Batch size (overrides config)")

    args = parser.parse_args()

    # Override config if specified
    overrides = {}
    if args.epochs:
        overrides["epochs"] = args.epochs
    if args.batch_size:
        overrides["data.batch_size"] = args.batch_size

    # Train
    trainer = train_from_config(config_path=args.config, **overrides)

    logger.info("Training completed successfully!")
