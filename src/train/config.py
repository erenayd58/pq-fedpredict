"""
Training configuration dataclass for PQ-FedPredict.

This module defines comprehensive training configuration with type hints,
validation, and serialization support for reproducible experiments.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


@dataclass
class OptimizerConfig:
    """Optimizer configuration."""

    name: str = "adam"  # adam, sgd, adamw, rmsprop
    learning_rate: float = 0.001
    clipnorm: Optional[float] = 1.0  # Gradient clipping by norm
    clipvalue: Optional[float] = None  # Gradient clipping by value

    # Optimizer-specific parameters
    beta_1: float = 0.9  # Adam beta_1
    beta_2: float = 0.999  # Adam beta_2
    epsilon: float = 1e-7
    momentum: float = 0.9  # For SGD
    weight_decay: float = 0.0  # For AdamW

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class LRScheduleConfig:
    """Learning rate schedule configuration."""

    type: Optional[str] = (
        "reduce_on_plateau"  # step, exponential, cosine, reduce_on_plateau, or None
    )

    # For step decay
    decay_rate: float = 0.5
    decay_steps: int = 10  # Decay every N epochs

    # For exponential decay
    decay_epochs: int = 10

    # For cosine annealing
    t_max: int = 50  # Maximum epochs for cosine cycle
    eta_min: float = 1e-6

    # For reduce on plateau
    monitor: str = "val_loss"
    factor: float = 0.5
    patience: int = 5
    min_delta: float = 0.0001

    min_lr: float = 1e-6

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class EarlyStoppingConfig:
    """Early stopping configuration."""

    enabled: bool = True
    monitor: str = "val_loss"
    patience: int = 15
    min_delta: float = 0.001
    mode: str = "min"  # min or max
    restore_best_weights: bool = True
    baseline: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class CheckpointConfig:
    """Model checkpoint configuration."""

    enabled: bool = True
    filepath: str = "experiments/models/checkpoint_{epoch:02d}.keras"
    monitor: str = "val_loss"
    save_best_only: bool = True
    save_weights_only: bool = False
    mode: str = "min"  # min or max
    save_freq: str = "epoch"  # epoch or integer (batches)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class AugmentationConfig:
    """Data augmentation configuration."""

    enabled: bool = True

    # Jitter (Gaussian noise)
    jitter_std: float = 0.01
    jitter_prob: float = 0.5

    # Scaling
    scaling_range: List[float] = field(default_factory=lambda: [0.95, 1.05])
    scaling_prob: float = 0.5

    # Time warping
    time_warp: bool = False
    time_warp_sigma: float = 0.2
    time_warp_knots: int = 4

    # Magnitude warping
    magnitude_warp: bool = False
    magnitude_warp_sigma: float = 0.2
    magnitude_warp_knots: int = 4

    # Window slicing (random crop)
    window_slice: bool = False
    window_slice_ratio: float = 0.9

    # Rotation (for multi-channel data)
    rotation: bool = False
    rotation_max_angle: float = 15.0

    # Permutation (split and permute segments)
    permutation: bool = False
    permutation_segments: int = 4

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class DataConfig:
    """Data loading and preprocessing configuration."""

    # Data source
    dataset_path: str = "experiments/50h_dataset"
    index_file: str = "index.jsonl"

    # Data split
    validation_split: float = 0.15
    test_split: float = 0.15
    split_method: str = "stratified"  # random, stratified, temporal

    # Batch loading
    batch_size: int = 32
    shuffle: bool = True
    prefetch_size: int = 2
    num_workers: int = 4
    cache: bool = False  # Cache dataset in memory

    # Class balancing
    class_weight: Optional[str] = "auto"  # auto, balanced, or None
    oversample_minority: bool = False
    undersample_majority: bool = False

    # Preprocessing
    normalize: bool = True
    remove_dc: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class LossConfig:
    """Loss function configuration."""

    # Classification loss
    classification_type: str = (
        "focal"  # focal, categorical_crossentropy, label_smoothing
    )
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    label_smoothing: float = 0.0

    # Regression loss (RUL)
    regression_type: str = "weighted_mae"  # weighted_mae, mse, huber, smooth_l1
    underestimation_penalty: float = 2.0
    overestimation_penalty: float = 1.0
    huber_delta: float = 1.0

    # Multi-task loss weighting
    classification_weight: float = 1.0
    rul_weight: float = 0.5
    adaptive_weights: bool = False  # Learn task weights during training

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class TrainingConfig:
    """Comprehensive training configuration."""

    # Project metadata
    project_name: str = "pq-fedpredict-v2"
    experiment_name: str = "cnn-bilstm-v2"
    run_name: Optional[str] = None
    seed: int = 42

    # Training hyperparameters
    epochs: int = 100
    initial_epoch: int = 0

    # Mixed precision training
    mixed_precision: bool = True

    # Sub-configurations
    data: DataConfig = field(default_factory=DataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    lr_schedule: LRScheduleConfig = field(default_factory=LRScheduleConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    loss: LossConfig = field(default_factory=LossConfig)

    # Logging
    log_dir: str = "experiments/logs"
    tensorboard: bool = True
    mlflow: bool = True
    mlflow_uri: str = "experiments/mlruns"
    log_frequency: int = 10  # Log every N batches
    profile_batch: Optional[List[int]] = None  # Profile these batches

    # Hardware
    device: str = "auto"  # auto, cpu, gpu, tpu
    gpu_memory_growth: bool = True
    distribute_strategy: Optional[str] = None  # mirrored, multi_worker, tpu

    # Reproducibility
    deterministic: bool = True
    benchmark_mode: bool = False

    # Validation
    validation_freq: int = 1  # Validate every N epochs

    # Output
    output_dir: str = "experiments/models"
    save_final_model: bool = True
    export_format: List[str] = field(default_factory=lambda: ["keras", "savedmodel"])

    def __post_init__(self):
        """Validate configuration after initialization."""
        # Ensure paths are Path objects
        self.output_dir = str(Path(self.output_dir))
        self.log_dir = str(Path(self.log_dir))
        self.data.dataset_path = str(Path(self.data.dataset_path))

        # Validate splits
        total_split = self.data.validation_split + self.data.test_split
        if total_split >= 1.0:
            raise ValueError(
                f"validation_split + test_split must be < 1.0, got {total_split}"
            )

        # Validate batch size
        if self.data.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.data.batch_size}")

        # Create output directories
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)

        # Set run name if not provided
        if self.run_name is None:
            from datetime import datetime

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_name = f"{self.experiment_name}_{timestamp}"

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        config_dict = asdict(self)
        return config_dict

    def save(self, filepath: Union[str, Path]) -> None:
        """
        Save configuration to file.

        Args:
            filepath: Path to save configuration (JSON or YAML)
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        config_dict = self.to_dict()

        if filepath.suffix == ".json":
            with open(filepath, "w") as f:
                json.dump(config_dict, f, indent=2)
        elif filepath.suffix in [".yaml", ".yml"]:
            with open(filepath, "w") as f:
                yaml.dump(config_dict, f, default_flow_style=False)
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}")

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "TrainingConfig":
        """
        Load configuration from dictionary.

        Args:
            config_dict: Configuration dictionary

        Returns:
            TrainingConfig instance
        """
        # Extract nested configs
        data_config = DataConfig(**config_dict.pop("data", {}))
        optimizer_config = OptimizerConfig(**config_dict.pop("optimizer", {}))
        lr_schedule_config = LRScheduleConfig(**config_dict.pop("lr_schedule", {}))
        early_stopping_config = EarlyStoppingConfig(
            **config_dict.pop("early_stopping", {})
        )
        checkpoint_config = CheckpointConfig(**config_dict.pop("checkpoint", {}))
        augmentation_config = AugmentationConfig(**config_dict.pop("augmentation", {}))
        loss_config = LossConfig(**config_dict.pop("loss", {}))

        return cls(
            data=data_config,
            optimizer=optimizer_config,
            lr_schedule=lr_schedule_config,
            early_stopping=early_stopping_config,
            checkpoint=checkpoint_config,
            augmentation=augmentation_config,
            loss=loss_config,
            **config_dict,
        )

    @classmethod
    def from_file(cls, filepath: Union[str, Path]) -> "TrainingConfig":
        """
        Load configuration from file.

        Args:
            filepath: Path to configuration file (JSON or YAML)

        Returns:
            TrainingConfig instance
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Configuration file not found: {filepath}")

        if filepath.suffix == ".json":
            with open(filepath, "r") as f:
                config_dict = json.load(f)
        elif filepath.suffix in [".yaml", ".yml"]:
            with open(filepath, "r") as f:
                config_dict = yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}")

        return cls.from_dict(config_dict)

    @classmethod
    def from_yaml_config(cls, yaml_path: Union[str, Path]) -> "TrainingConfig":
        """
        Load configuration from existing YAML config (like model_config_v2.yaml).

        Args:
            yaml_path: Path to YAML configuration file

        Returns:
            TrainingConfig instance
        """
        yaml_path = Path(yaml_path)

        with open(yaml_path, "r") as f:
            cfg = yaml.safe_load(f)

        # Map YAML config to TrainingConfig
        project = cfg.get("project", {})
        data_cfg = cfg.get("data", {})
        train_cfg = cfg.get("train", {})
        aug_cfg = train_cfg.get("augmentation", {})
        loss_cfg = cfg.get("loss", {})
        logging_cfg = cfg.get("logging", {})
        hardware_cfg = cfg.get("hardware", {})

        # Build sub-configs
        data_config = DataConfig(
            dataset_path=data_cfg.get("source", "experiments/50h_dataset"),
            batch_size=train_cfg.get("batch_size", 32),
            validation_split=train_cfg.get("validation_split", 0.15),
            class_weight=train_cfg.get("class_weight"),
            num_workers=hardware_cfg.get("num_workers", 4),
            prefetch_size=hardware_cfg.get("prefetch_size", 2),
        )

        optimizer_config = OptimizerConfig(
            name=train_cfg.get("optimizer", "adam"),
            learning_rate=train_cfg.get("learning_rate", 0.001),
            clipnorm=train_cfg.get("clipnorm"),
        )

        lr_sched = train_cfg.get("lr_schedule", {})
        lr_schedule_config = LRScheduleConfig(
            type=lr_sched.get("type"),
            decay_rate=lr_sched.get("decay_rate", 0.5),
            decay_steps=lr_sched.get("decay_steps", 10),
            min_lr=lr_sched.get("min_lr", 1e-6),
        )

        early_stop = train_cfg.get("early_stopping", {})
        early_stopping_config = EarlyStoppingConfig(
            enabled=early_stop.get("enabled", True),
            monitor=early_stop.get("monitor", "val_loss"),
            patience=early_stop.get("patience", 15),
            min_delta=early_stop.get("min_delta", 0.001),
            restore_best_weights=early_stop.get("restore_best_weights", True),
        )

        ckpt = train_cfg.get("checkpoint", {})
        checkpoint_config = CheckpointConfig(
            enabled=ckpt.get("enabled", True),
            filepath=ckpt.get("filepath", "experiments/models/checkpoint.keras"),
            monitor=ckpt.get("monitor", "val_loss"),
            save_best_only=ckpt.get("save_best_only", True),
        )

        augmentation_config = AugmentationConfig(
            enabled=aug_cfg.get("enabled", True),
            jitter_std=aug_cfg.get("jitter_std", 0.01),
            scaling_range=aug_cfg.get("scaling_range", [0.95, 1.05]),
            time_warp=aug_cfg.get("time_warp", False),
        )

        class_loss = loss_cfg.get("classification", {})
        reg_loss = loss_cfg.get("regression", {})
        task_weights = loss_cfg.get("task_weights", {})

        loss_config = LossConfig(
            classification_type=class_loss.get("type", "focal"),
            focal_alpha=class_loss.get("alpha", 0.25),
            focal_gamma=class_loss.get("gamma", 2.0),
            label_smoothing=class_loss.get("label_smoothing", 0.0),
            regression_type=reg_loss.get("type", "weighted_mae"),
            underestimation_penalty=reg_loss.get("underestimation_penalty", 2.0),
            overestimation_penalty=reg_loss.get("overestimation_penalty", 1.0),
            classification_weight=task_weights.get("classification", 1.0),
            rul_weight=task_weights.get("rul", 0.5),
            adaptive_weights=loss_cfg.get("adaptive_weights", False),
        )

        return cls(
            project_name=project.get("name", "pq-fedpredict-v2"),
            experiment_name=project.get("experiment_name", "cnn-bilstm-v2"),
            seed=project.get("seed", 42),
            epochs=train_cfg.get("epochs", 100),
            mixed_precision=train_cfg.get("mixed_precision", True),
            data=data_config,
            optimizer=optimizer_config,
            lr_schedule=lr_schedule_config,
            early_stopping=early_stopping_config,
            checkpoint=checkpoint_config,
            augmentation=augmentation_config,
            loss=loss_config,
            tensorboard=logging_cfg.get("tensorboard", True),
            log_dir=logging_cfg.get("tensorboard_dir", "experiments/logs"),
            mlflow_uri=project.get("mlflow_uri", "experiments/mlruns"),
            log_frequency=logging_cfg.get("log_frequency", 10),
            profile_batch=logging_cfg.get("profile_batch"),
            device=hardware_cfg.get("device", "auto"),
            gpu_memory_growth=hardware_cfg.get("gpu_memory_growth", True),
        )


def create_default_config() -> TrainingConfig:
    """
    Create default training configuration.

    Returns:
        TrainingConfig with default values
    """
    return TrainingConfig()


if __name__ == "__main__":
    # Example usage
    config = create_default_config()
    print("Default training configuration created")

    # Save example
    config.save("config/train_config_example.yaml")
    print("Saved example config to config/train_config_example.yaml")

    # Load from model_config_v2.yaml
    try:
        config_v2 = TrainingConfig.from_yaml_config("config/model_config_v2.yaml")
        print(f"Loaded config from model_config_v2.yaml: {config_v2.project_name}")
    except Exception as e:
        print(f"Could not load model_config_v2.yaml: {e}")
