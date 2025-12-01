# CNN-BiLSTM v2: Advanced Multi-Task Architecture

## Overview

The CNN-BiLSTM v2 is a production-ready deep learning architecture for CNC predictive maintenance, featuring multi-task learning, attention mechanisms, and residual connections.

## Architecture

```
Input (2048 × 13)
    ↓
┌───────────────────────────────────┐
│   CNN Feature Extraction          │
│   - Residual Blocks (optional)    │
│   - Batch Normalization            │
│   - MaxPooling                     │
│   Filters: [64, 128, 256]          │
│   Kernels: [7, 5, 3]               │
└───────────────────────────────────┘
    ↓ (256 × 256 features)
┌───────────────────────────────────┐
│   Bidirectional LSTM              │
│   Units: 128 (× 2 directions)     │
│   Dropout: 0.3                     │
└───────────────────────────────────┘
    ↓ (256 × 256 features)
┌───────────────────────────────────┐
│   Temporal Attention              │
│   Attention Units: 128             │
│   → Learns time step importance    │
└───────────────────────────────────┘
    ↓ (256 features)
┌───────────────────────────────────┐
│   Shared Dense Layers             │
│   [256, 128] with BN & Dropout    │
└───────────────────────────────────┘
    ↓
    ├────────────────────┬───────────────────┐
    ↓                    ↓                   ↓
┌─────────────┐   ┌──────────────┐   ┌──────────────┐
│Classification│   │  RUL Head    │   │              │
│    Head      │   │              │   │              │
│  Dense(128)  │   │  Dense(64)   │   │              │
│     ↓        │   │     ↓        │   │              │
│ Softmax(25)  │   │ Linear(1)    │   │              │
└─────────────┘   └──────────────┘   └──────────────┘
      ↓                  ↓
 Classification      RUL Prediction
  (24 faults +       (hours)
   1 healthy)
```

## Key Features

### 1. Multi-Task Learning

The model simultaneously performs:
- **Failure Classification**: 25-class classification (24 failure modes + healthy)
- **RUL Regression**: Remaining Useful Life prediction in hours

Benefits:
- Shared representations improve generalization
- Efficient use of labeled data
- Better feature learning

### 2. Residual Connections

```python
# Residual Block
x_shortcut = x
x = Conv1D(filters)(x)
x = BatchNorm()(x)
x = Activation()(x)
x = Conv1D(filters)(x)
x = BatchNorm()(x)
x = x + x_shortcut  # Skip connection
x = Activation()(x)
```

Benefits:
- Easier training of deep networks
- Mitigates vanishing gradient problem
- Better gradient flow

### 3. Temporal Attention Mechanism

The attention mechanism learns to focus on relevant time steps:

```
Attention Score = softmax(tanh(W·h + b))
Context Vector = Σ(Attention Score × h)
```

Benefits:
- Captures long-range dependencies
- Interprets which time steps are important
- Improves critical failure detection

### 4. Custom Loss Functions

#### Focal Loss (Classification)
```
FL(p_t) = -α(1 - p_t)^γ log(p_t)
```
- Addresses class imbalance
- Focuses on hard examples
- α = 0.25, γ = 2.0

#### Weighted MAE (RUL Regression)
```
L = Σ w·|y_true - y_pred|
where w = 2.0 if underestimation, 1.0 otherwise
```
- Penalizes underestimation more (safety critical)
- Asymmetric loss for RUL

## Model Configuration

### Default Architecture

```python
config = {
    # CNN
    "cnn_filters": [64, 128, 256],
    "cnn_kernels": [7, 5, 3],
    "pool_sizes": [2, 2, 2],
    "use_residual": True,
    
    # BiLSTM
    "bilstm_units": 128,
    
    # Attention
    "use_attention": True,
    "attention_units": 128,
    
    # Dense
    "dense_units": [256, 128],
    
    # Regularization
    "dropout": 0.3,
    "batch_norm": True,
    "l2_reg": 1e-4,
    
    # Multi-task
    "multi_task": True,
    "activation": "relu",
}
```

### Performance Targets

| Metric | Target | Description |
|--------|--------|-------------|
| F1-weighted | ≥0.88 | Overall classification performance |
| Recall (critical) | ≥0.95 | Critical failure detection |
| MAE (RUL) | ≤20h | RUL prediction accuracy |
| Inference Latency | <100ms | Edge device requirement |
| Model Size | <50MB (full), <5MB (quantized) | Edge deployment |

## Usage

### 1. Basic Training

```python
from src.models import create_model

# Create model
model = create_model(
    input_shape=(2048, 13),
    n_classes=25,
)

# Compile
model.compile()

# Train
history = model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=100,
    batch_size=32,
)
```

### 2. With Custom Configuration

```python
from src.models import CNNBiLSTMV2

custom_config = {
    "cnn_filters": [32, 64, 128],
    "bilstm_units": 64,
    "dropout": 0.2,
}

model = CNNBiLSTMV2(
    input_shape=(2048, 13),
    n_classes=25,
    config=custom_config,
)

model.compile()
```

### 3. Feature Extraction for XAI

```python
# Extract intermediate features
cnn_features = model.get_feature_extractor("cnn_features")
attention_features = model.get_feature_extractor("attention_features")

# Get features for a sample
features = cnn_features(x_sample)
```

### 4. Uncertainty Estimation

```python
# MC Dropout for uncertainty
results = model.predict_with_uncertainty(
    x_test,
    n_iterations=10,
)

# Get mean predictions and uncertainty
cls_mean = results["classification_mean"]
cls_std = results["classification_std"]  # Uncertainty
```

### 5. Export for Edge Deployment

```python
# Export to TFLite
model.export_to_tflite(
    filepath="model.tflite",
    quantize=True,
)
```

## Training Best Practices

### 1. Data Preparation
- Use sliding windows with 50% overlap
- Normalize sensor data (standard scaling)
- Apply class weights for imbalanced data

### 2. Hyperparameter Tuning
- Start with default configuration
- Tune learning rate first (1e-4 to 1e-2)
- Adjust dropout (0.2-0.4) based on overfitting
- Experiment with BiLSTM units (64-256)

### 3. Callbacks
```python
from src.models.callbacks import get_callbacks

callbacks = get_callbacks(
    checkpoint_path="best_model.keras",
    monitor="val_loss",
    patience=15,
    lr_schedule="step",
    initial_lr=0.001,
)

model.fit(..., callbacks=callbacks)
```

### 4. Mixed Precision Training
```python
# Enable for faster training on GPU
policy = tf.keras.mixed_precision.Policy("mixed_float16")
tf.keras.mixed_precision.set_global_policy(policy)
```

## Model Variants

### 1. Classification Only
```python
config = {"multi_task": False}
model = CNNBiLSTMV2(input_shape=(2048, 13), n_classes=25, config=config)
```

### 2. Without Attention
```python
config = {"use_attention": False}
model = CNNBiLSTMV2(input_shape=(2048, 13), n_classes=25, config=config)
```

### 3. Lightweight (Edge)
```python
config = {
    "cnn_filters": [32, 64],
    "cnn_kernels": [5, 3],
    "pool_sizes": [2, 2],
    "bilstm_units": 64,
    "attention_units": 64,
    "dense_units": [128],
}
model = CNNBiLSTMV2(input_shape=(2048, 13), n_classes=25, config=config)
```

## Performance Optimization

### 1. Data Pipeline
```python
# Use tf.data for efficient loading
dataset = tf.data.Dataset.from_tensor_slices((x, y))
dataset = dataset.shuffle(1000).batch(32).prefetch(tf.data.AUTOTUNE)
```

### 2. GPU Utilization
```python
# Enable memory growth
gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

### 3. Quantization
- **Dynamic Range**: 4x smaller, minimal accuracy loss
- **Float16**: 2x smaller, negligible accuracy loss
- **Full Integer (INT8)**: 4x smaller, <2% accuracy loss, requires calibration

## Troubleshooting

### Issue: Model not converging
**Solution:**
- Reduce learning rate (try 1e-4)
- Add gradient clipping
- Check data normalization
- Reduce model complexity

### Issue: Overfitting
**Solution:**
- Increase dropout (0.4-0.5)
- Add more L2 regularization
- Use data augmentation
- Reduce model capacity

### Issue: Slow training
**Solution:**
- Enable mixed precision
- Use larger batch size
- Optimize data pipeline
- Use GPU acceleration

### Issue: Poor RUL prediction
**Solution:**
- Adjust RUL loss weight
- Check RUL label distribution
- Try different underestimation penalty
- Normalize RUL values

## References

1. **Residual Networks**: He et al. "Deep Residual Learning for Image Recognition" (2016)
2. **Attention Mechanism**: Bahdanau et al. "Neural Machine Translation by Jointly Learning to Align and Translate" (2015)
3. **Focal Loss**: Lin et al. "Focal Loss for Dense Object Detection" (2017)
4. **Multi-Task Learning**: Kendall et al. "Multi-Task Learning Using Uncertainty to Weigh Losses" (2018)

## Citation

If you use this architecture in your research, please cite:

```bibtex
@software{pq_fedpredict_v2,
  title={CNN-BiLSTM v2: Advanced Multi-Task Architecture for CNC Predictive Maintenance},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/pq-fedpredict}
}
```

## License

MIT License - See LICENSE file for details.

