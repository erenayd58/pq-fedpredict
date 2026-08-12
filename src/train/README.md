# Training Pipeline - PQ-FedPredict

Comprehensive production-grade training infrastructure for CNN-BiLSTM models with federated learning support.

## 📋 Overview

This module provides a complete training pipeline with:

- **Efficient Data Loading**: Batch loading from NPZ files with prefetching and caching
- **Data Augmentation**: Time-series augmentation (jittering, scaling, warping, etc.)
- **Mixed Precision Training**: Faster training with TF mixed_float16
- **Advanced Callbacks**: Early stopping, checkpointing, LR scheduling
- **Experiment Tracking**: MLflow and TensorBoard integration
- **Hyperparameter Tuning**: Automated optimization with Optuna
- **Multi-task Learning**: Classification + RUL regression
- **Class Balancing**: Weighted sampling for imbalanced datasets

## 🏗️ Architecture

```
src/train/
├── config.py                    # Training configuration dataclass
├── data_loader.py              # Efficient NPZ data loading
├── augmentation.py             # Time-series augmentation
├── trainer.py                  # Main training orchestrator
├── hyperparameter_tuning.py    # Optuna integration
└── README.md                   # This file
```

## 🚀 Quick Start

### Basic Training

```python
from src.train.config import TrainingConfig
from src.train.trainer import Trainer

# Load configuration
config = TrainingConfig.from_yaml_config("config/model_config_v2.yaml")

# Create trainer
trainer = Trainer(config=config)

# Train model
history = trainer.fit()

# Evaluate
X_test, y_test = ...  # Your test data
metrics = trainer.evaluate(X_test, y_test)
print(f"Test metrics: {metrics}")

# Predict
predictions = trainer.predict(X_test)
```

### Training from Command Line

```bash
# Basic training
python -m src.train.trainer --config config/model_config_v2.yaml

# With custom dataset
python -m src.train.trainer \
  --config config/model_config_v2.yaml \
  --dataset experiments/my_dataset

# Override epochs and batch size
python -m src.train.trainer \
  --config config/model_config_v2.yaml \
  --epochs 50 \
  --batch-size 64
```

## 📊 Configuration

### Create Configuration Programmatically

```python
from src.train.config import (
    TrainingConfig,
    DataConfig,
    OptimizerConfig,
    LRScheduleConfig,
    AugmentationConfig,
)

# Create configuration
config = TrainingConfig(
    project_name="my-project",
    experiment_name="exp-001",
    epochs=100,
    seed=42,
)

# Configure data loading
config.data = DataConfig(
    dataset_path="experiments/dataset",
    batch_size=32,
    validation_split=0.15,
    class_weight="auto",
)

# Configure optimizer
config.optimizer = OptimizerConfig(
    name="adam",
    learning_rate=0.001,
    clipnorm=1.0,
)

# Configure augmentation
config.augmentation = AugmentationConfig(
    enabled=True,
    jitter_std=0.01,
    scaling_range=[0.95, 1.05],
    time_warp=True,
)

# Save configuration
config.save("my_config.yaml")
```

### Load from Existing YAML

```python
# From model_config_v2.yaml
config = TrainingConfig.from_yaml_config("config/model_config_v2.yaml")

# From custom training config
config = TrainingConfig.from_file("my_config.yaml")
```

## 🔄 Data Loading

### Single Dataset

```python
from src.train.data_loader import DatasetLoader

# Create loader
loader = DatasetLoader(
    index_path="experiments/dataset/index.jsonl",
    batch_size=32,
    shuffle=True,
    cache=True,
)

# Load and split data
(X_train, y_train, rul_train), \
(X_val, y_val, rul_val), \
(X_test, y_test, rul_test) = loader.load_all_data(
    validation_split=0.15,
    test_split=0.15,
)

# Create TF datasets
train_dataset = loader.create_tf_dataset(X_train, y_train, rul_train)
val_dataset = loader.create_tf_dataset(X_val, y_val, rul_val, shuffle=False)

# Compute class weights
class_weights = loader.compute_class_weights(y_train)
```

### Federated Learning (Multiple Clients)

```python
from src.train.data_loader import MultiClientDataLoader

# Create multi-client loader
loader = MultiClientDataLoader(
    dataset_root="experiments/50h_dataset",
    client_ids=["client_01", "client_02", "client_03"],
    batch_size=32,
)

# Load data for specific client
train, val, test = loader.load_client_data("client_01")

# Load all clients
all_data = loader.load_all_clients()
```

## 🎨 Data Augmentation

### Basic Augmentation

```python
from src.train.augmentation import TimeSeriesAugmenter

# Create augmenter
augmenter = TimeSeriesAugmenter(
    jitter_std=0.01,
    jitter_prob=0.5,
    scaling_range=(0.95, 1.05),
    scaling_prob=0.5,
    time_warp=True,
    rotation=True,
    seed=42,
)

# Augment data
X_aug, y_aug = augmenter.augment(X, y)

# Use with TF dataset
tf_augment = augmenter.create_tf_augmentation()
dataset = dataset.map(tf_augment)
```

### MixUp Augmentation

```python
from src.train.augmentation import MixUp

mixup = MixUp(alpha=0.2)
X_mixed, y_mixed = mixup.mixup(X, y_onehot)
```

### Available Augmentations

- **Jitter**: Gaussian noise injection
- **Scaling**: Random amplitude scaling
- **Time Warping**: Non-linear time distortion
- **Magnitude Warping**: Smooth amplitude changes
- **Window Slicing**: Random cropping and resizing
- **Rotation**: 3D rotation for accelerometer data
- **Permutation**: Segment shuffling
- **MixUp**: Virtual example generation

## 🔧 Hyperparameter Tuning

### Basic Tuning

```python
from src.train.hyperparameter_tuning import HyperparameterTuner

# Create tuner
tuner = HyperparameterTuner(
    base_config=config,
    n_trials=50,
    study_name="my-tuning",
)

# Define search space
search_space = {
    "learning_rate": {"low": 1e-5, "high": 1e-2, "log": True},
    "batch_size": {"choices": [16, 32, 64]},
    "dropout": {"low": 0.1, "high": 0.5},
    "cnn_filters": {
        "min_layers": 2,
        "max_layers": 4,
        "choices": [32, 64, 128, 256],
    },
}

# Run optimization
study = tuner.optimize(search_space, metric="val_loss")

# Save results
tuner.save_study(study, "experiments/tuning_results")

# Get best configuration
best_config = tuner.create_best_config(study)
```

### Command Line Tuning

```bash
python -m src.train.hyperparameter_tuning \
  --config config/model_config_v2.yaml \
  --trials 50 \
  --output experiments/tuning \
  --study-name pq-tuning
```

## 📈 Advanced Features

### Mixed Precision Training

```python
config.mixed_precision = True  # Enable for faster training
```

### Learning Rate Schedules

```python
# Step decay
config.lr_schedule.type = "step"
config.lr_schedule.decay_rate = 0.5
config.lr_schedule.decay_steps = 10

# Cosine annealing
config.lr_schedule.type = "cosine"
config.lr_schedule.t_max = 50
config.lr_schedule.eta_min = 1e-6

# Reduce on plateau
config.lr_schedule.type = "reduce_on_plateau"
config.lr_schedule.factor = 0.5
config.lr_schedule.patience = 5
```

### Early Stopping

```python
config.early_stopping.enabled = True
config.early_stopping.monitor = "val_loss"
config.early_stopping.patience = 15
config.early_stopping.min_delta = 0.001
```

### Model Checkpointing

```python
config.checkpoint.enabled = True
config.checkpoint.filepath = "experiments/models/best_model.keras"
config.checkpoint.monitor = "val_loss"
config.checkpoint.save_best_only = True
```

### Resume Training

```python
trainer = Trainer(
    config=config,
    resume_from="experiments/models/checkpoint.keras"
)
history = trainer.fit()
```

## 🧪 Testing

### Run Unit Tests

```bash
# Test data loader
pytest tests/unit/test_data_loader.py -v

# Test augmentation
pytest tests/unit/test_augmentation.py -v

# Test all units
pytest tests/unit/ -v
```

### Run Integration Tests

```bash
# Full training pipeline
pytest tests/integration/test_training_pipeline.py -v

# Specific test
pytest tests/integration/test_training_pipeline.py::test_end_to_end_training -v
```

## 📝 Best Practices

### 1. Configuration Management

- Always save configuration with experiments
- Use version control for configs
- Document hyperparameter choices

### 2. Data Pipeline

- Use prefetching and caching for speed
- Monitor data loading time
- Validate data shapes early

### 3. Training

- Start with small epochs to verify pipeline
- Monitor GPU/CPU utilization
- Use mixed precision for speed
- Enable gradient clipping for stability

### 4. Experiment Tracking

- Use meaningful experiment names
- Log all hyperparameters
- Save model checkpoints
- Track metrics consistently

### 5. Debugging

- Disable augmentation initially
- Use small batch sizes for debugging
- Check data distribution
- Verify loss values are reasonable

## 🔍 Troubleshooting

### Out of Memory

```python
# Reduce batch size
config.data.batch_size = 16

# Disable caching
config.data.cache = False

# Enable gradient accumulation (custom implementation needed)
```

### Slow Training

```python
# Enable mixed precision
config.mixed_precision = True

# Increase prefetch
config.data.prefetch_size = 4

# Use more workers
config.data.num_workers = 8
```

### Poor Convergence

```python
# Reduce learning rate
config.optimizer.learning_rate = 0.0001

# Enable gradient clipping
config.optimizer.clipnorm = 1.0

# Increase dropout
config.augmentation.jitter_std = 0.02
```

### Overfitting

```python
# Enable augmentation
config.augmentation.enabled = True

# Increase dropout
# (Set in model config)

# Add L2 regularization
# (Set in model config)
```

## 📚 API Reference

See inline documentation in each module:

- `config.py`: Configuration classes
- `data_loader.py`: Data loading utilities
- `augmentation.py`: Augmentation techniques
- `trainer.py`: Training orchestrator
- `hyperparameter_tuning.py`: Optuna integration

## 🎯 Examples

Complete examples available in:

- `examples/train_cnn_bilstm_v2.py`: Full training example
- `tests/integration/test_training_pipeline.py`: Integration tests with examples

## 📄 License

Part of PQ-FedPredict project. See main LICENSE file.

