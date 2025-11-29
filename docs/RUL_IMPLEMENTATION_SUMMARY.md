# RUL Pipeline Implementation Summary

**Project:** PQ-FedPredict  
**Version:** 1.0  
**Date:** 2025-11-29  
**Status:** ✅ COMPLETE

---

## 📋 Executive Summary

Successfully implemented an **industrial-grade RUL (Remaining Useful Life) and labeling pipeline** for the PQ-FedPredict project, following a **similarity-based modeling approach** as described in MathWorks' predictive maintenance methodology.

The implementation provides:
- ✅ Complete RUL computation pipeline from sensor streams to labeled windows
- ✅ Multi-task learning support (fault classification + RUL regression)
- ✅ Proper handling of censored runs and missing data
- ✅ Backward-compatible schema versioning (v1.1.0 → v1.2.0)
- ✅ Comprehensive testing suite with 50+ test cases
- ✅ Full documentation and usage examples

---

## 🎯 Key Components Implemented

### 1. Documentation (`docs/`)

#### `docs/rul_design.md`
- **Purpose:** Complete specification of RUL definition, similarity-based approach, and pipeline architecture
- **Key Sections:**
  - RUL mathematical definition: `RUL = max(0, t_fail - t_center)`
  - Similarity model explanation (vs survival/degradation models)
  - Multi-task learning architecture (classification + regression)
  - Timeline-based labeling strategy
  - Censoring policy handling
  - Production integration guidelines

### 2. Data Contract v1.2.0 (`schemas/v1.2.0/`)

Extended schemas with RUL-ready fields while maintaining backward compatibility:

#### `sensor_timeseries.schema.json`
- **New Optional Fields:**
  - `run_id`: Run/session identifier for trajectory tracking
  - `failure_events[]`: Array of failure event metadata
    - `ts_start`, `ts_end`: ISO 8601 timestamps
    - `fault_label`: F1-F24 or HEALTHY
    - `severity`, `subsystem`
  - `maintenance_events[]`: Array of maintenance interventions
    - `ts`, `action`, `component`, `maint_type`
  - `operating_mode`: Extended enum with "no_load" added
  
#### `event_log.schema.json` & `maintenance_log.schema.json`
- Added `is_failure_event`, `run_id`, `censored_run` fields
- Support for RUL trajectory tracking

**Compatibility:** All v1.1.0 data remains valid under v1.2.0 (additive changes only)

### 3. Fault Taxonomy Configuration (`src/config/fault_taxonomy.json`)

Centralized configuration for all 25 fault classes:

```json
{
  "version": "2.2",
  "fault_labels": {"HEALTHY": 0, "F1": 1, ..., "F24": 24},
  "subsystem_mapping": {"F1": "SPINDLE", ...},
  "criticality": {"CRITICAL": ["F2", "F7"], ...},
  "typical_lead_times": {"F1": "2-4 weeks", ...}
}
```

**Purpose:** Single source of truth for label mappings, eliminating hardcoded constants

### 4. Labeling Utilities (`src/utils/labeling.py`)

Core utility functions for label management:

**Key Functions:**
- `load_fault_taxonomy()`: Load taxonomy from JSON with caching
- `map_label_str_to_int()`: Convert fault strings to class indices
- `map_int_to_label_str()`: Reverse mapping for interpretation
- `resolve_label_from_timeline()`: Get fault label at any timestamp
- `extract_failure_time_from_timeline()`: Find first failure onset
- `compute_rul()`: Calculate RUL with proper clipping
- `validate_timeline()`: Check timeline integrity (gaps, overlaps, etc.)

**Features:**
- Alias support (healthy/HEALTHY/ok → 0)
- Comprehensive error handling
- Timeline validation with detailed error messages

### 5. Synthetic Generator Extension (`src/scripts/gen_synth.py`)

**Changes Made:**
- Added `run_metadata.json` generation per client
- Extracts failure events from timeline
- Converts timeline to ISO 8601 timestamps
- Adds censoring flag for healthy-only runs

**Output Example:**
```json
{
  "run_id": "client_01_run_001",
  "component": "spindle",
  "run_start_ts": "2023-11-15T10:00:00Z",
  "run_end_ts": "2023-11-15T11:00:00Z",
  "duration_seconds": 3600.0,
  "timeline_seconds": [[0.0, 600.0, "healthy"], [600.0, 3600.0, "F1"]],
  "failure_events": [
    {
      "ts_start": "2023-11-15T10:10:00Z",
      "fault_label": "F1",
      "subsystem": "SPINDLE"
    }
  ],
  "censored": false
}
```

**Backward Compatibility:** Preserved all existing CLI arguments and behaviors

### 6. RUL Windowing Pipeline (`src/pipeline/rul_labeling.py`)

**Core Module:** Converts sensor streams + timelines → labeled windows

#### Main Function: `build_windows_from_stream()`

**Inputs:**
- `stream_jsonl_path`: Sensor data stream
- `timeline_json_path`: Timeline or run_metadata.json
- `window_size_s`, `hop_size_s`: Windowing parameters
- `fault_taxonomy`: Label mapping dictionary
- `censoring_policy`: "skip_censored" or "encode_nan"
- `time_unit`: "seconds" or "hours"

**Outputs:**
- `pandas.DataFrame` with columns:
  - `X`: Window data array (C × W)
  - `y_cls`: Integer fault class (0-24)
  - `y_rul`: RUL value (float or NaN)
  - `t_center`: Window center timestamp
  - `label_str`, `window_id`, `quality`, ...

**Features:**
- Integrates with existing `windowing.py` infrastructure
- Custom labeler function for RUL computation
- Handles censored runs per policy
- Automatic timeline validation
- Comprehensive logging of statistics

#### CLI Usage:

```bash
python -m src.pipeline.rul_labeling \
  --stream experiments/client_01/stream.jsonl \
  --timeline experiments/client_01/run_metadata.json \
  --out experiments/client_01/windows.parquet \
  --window-size 0.32 \
  --hop-size 0.08 \
  --censoring-policy skip_censored \
  --time-unit seconds
```

### 7. Multi-Task Dataloader (`src/data/dataloader.py`)

**PyTorch-compatible dataset for multi-task learning**

#### `RULDataset` Class

**Features:**
- Three task modes: "classification", "regression", "multi"
- Automatic normalization (per-channel z-score)
- Metadata return support
- NaN RUL handling

**Usage Example:**

```python
from src.data.dataloader import load_dataset_from_parquet, create_multitask_batch
from torch.utils.data import DataLoader

dataset = load_dataset_from_parquet(
    "windows.parquet",
    task_mode="multi",
    normalize=True
)

dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    collate_fn=create_multitask_batch
)

for batch in dataloader:
    X = batch["X"]              # (B, C, W)
    y_cls = batch["y_cls"]      # (B,)
    y_rul = batch["y_rul"]      # (B,)
    mask = batch["rul_valid_mask"]  # (B,) boolean
    
    # Use mask to ignore censored samples in RUL loss
    rul_loss = mse_loss(y_rul_pred[mask], y_rul[mask])
```

#### Custom Collate Function: `create_multitask_batch()`

**Purpose:** Handle NaN RUL values by creating a validity mask

**Output:**
```python
{
    "X": torch.Tensor(B, C, W),
    "y_cls": torch.Tensor(B,),
    "y_rul": torch.Tensor(B,),
    "rul_valid_mask": torch.BoolTensor(B,)  # False where RUL is NaN
}
```

#### Dataset Splitting: `split_dataset()`

```python
train_ds, val_ds, test_ds = split_dataset(
    dataset,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    shuffle=True,
    random_state=42
)
```

### 8. Schema Validation (`validate_batch_v2.py`)

**Enhanced validation script with multi-version support**

**Features:**
- Auto-detects schema version from `schema_ver` field
- Supports v1.0.0, v1.1.0, v1.2.0 simultaneously
- Backward compatible with existing `validate_batch.py`
- Detailed error reporting with reject files

**Usage:**

```bash
# Validate specific files
python validate_batch_v2.py data/stream.jsonl --version v1.2.0

# Run default test suite
python validate_batch_v2.py
```

### 9. Comprehensive Test Suite (`tests/`)

#### `tests/test_labeling_utils.py` (18 test cases)
- Taxonomy loading and mapping
- Timeline resolution at various timestamps
- RUL computation (normal, censored, negative)
- Timeline validation (overlaps, gaps, formats)
- Alias handling and case insensitivity

#### `tests/test_rul_labeling.py` (15 test cases)
- Window building from streams + timelines
- Censoring policy handling (skip vs encode_nan)
- RUL time unit conversion (seconds vs hours)
- Parquet save/load roundtrip
- Max records limiting
- Invalid file/format error handling

#### `tests/test_dataloader.py` (17 test cases)
- Dataset creation in all task modes
- Normalization verification
- Censored sample handling
- Batch creation with validity masks
- Dataset splitting (with/without shuffle)
- PyTorch DataLoader integration
- Error handling for invalid inputs

**Total Test Coverage:** 50+ test cases across all core modules

**Run Tests:**
```bash
pytest tests/test_labeling_utils.py -v
pytest tests/test_rul_labeling.py -v
pytest tests/test_dataloader.py -v
```

---

## 📊 Data Flow Architecture

```
┌─────────────────────────────────────────────────────────┐
│  1. SYNTHETIC GENERATOR (gen_synth.py)                  │
│     - Generates sensor streams (stream.jsonl)           │
│     - Emits run_metadata.json with timeline + failures  │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│  2. RUL WINDOWING PIPELINE (rul_labeling.py)            │
│     - Loads stream + timeline                           │
│     - Slides windows with hop                           │
│     - Resolves (y_cls, y_rul) per window                │
│     - Handles censored runs                             │
│     → windows.parquet (DataFrame)                       │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│  3. DATALOADER (dataloader.py)                          │
│     - Loads windows.parquet                             │
│     - Normalizes X per channel                          │
│     - Creates batches with RUL validity masks           │
│     → DataLoader(batch={X, y_cls, y_rul, mask})        │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│  4. TRAINING LOOP (user implementation)                 │
│     - Multi-task loss:                                  │
│       L = w_cls * CrossEntropy(y_cls)                   │
│         + w_rul * MSE(y_rul[valid_mask])                │
│     - Logs metrics: F1-score, RUL MAE                   │
└─────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start Guide

### Step 1: Generate Synthetic Data with RUL Metadata

```bash
python -m src.scripts.gen_synth \
  --out experiments/rul_demo \
  --hours 10 \
  --clients 3 \
  --seed 42 \
  --label-source single_fault:F1
```

**Output:**
```
experiments/rul_demo/
├── client_01/
│   ├── stream.jsonl           # Sensor data
│   ├── timeline.json           # Timeline (legacy)
│   └── run_metadata.json       # NEW: RUL-ready metadata
├── client_02/...
├── client_03/...
└── synth_meta.json
```

### Step 2: Build Windowed Dataset with RUL Labels

```bash
python -m src.pipeline.rul_labeling \
  --stream experiments/rul_demo/client_01/stream.jsonl \
  --timeline experiments/rul_demo/client_01/run_metadata.json \
  --out experiments/rul_demo/client_01/windows.parquet \
  --window-size 0.32 \
  --hop-size 0.08 \
  --censoring-policy skip_censored
```

**Output:** `windows.parquet` with columns `[X, y_cls, y_rul, t_center, ...]`

### Step 3: Create Multi-Task Dataloader

```python
from src.data.dataloader import load_dataset_from_parquet, create_multitask_batch
from torch.utils.data import DataLoader

# Load dataset
dataset = load_dataset_from_parquet(
    "experiments/rul_demo/client_01/windows.parquet",
    task_mode="multi",
    normalize=True
)

# Create dataloader
dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    collate_fn=create_multitask_batch
)

print(f"Dataset size: {len(dataset)}")
print(f"Batches per epoch: {len(dataloader)}")
```

### Step 4: Training Loop Integration (Pseudo-code)

```python
import torch
import torch.nn as nn

# Multi-task loss
cls_loss_fn = nn.CrossEntropyLoss()
rul_loss_fn = nn.MSELoss()

for epoch in range(num_epochs):
    for batch in dataloader:
        X = batch["X"].to(device)
        y_cls = batch["y_cls"].to(device)
        y_rul = batch["y_rul"].to(device)
        rul_valid_mask = batch["rul_valid_mask"].to(device)
        
        # Forward pass
        y_cls_pred, y_rul_pred = model(X)
        
        # Classification loss
        loss_cls = cls_loss_fn(y_cls_pred, y_cls)
        
        # RUL loss (only on valid samples)
        if rul_valid_mask.any():
            loss_rul = rul_loss_fn(
                y_rul_pred[rul_valid_mask],
                y_rul[rul_valid_mask]
            )
        else:
            loss_rul = torch.tensor(0.0, device=device)
        
        # Combined loss
        loss = w_cls * loss_cls + w_rul * loss_rul
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

---

## 🔍 Design Decisions & Rationale

### 1. Similarity-Based RUL Approach

**Why:** CNC predictive maintenance involves:
- Multi-sensor data (vibration, current, temperature, acoustic)
- Complex, non-monotonic degradation patterns
- 24 distinct fault modes with different signatures

**Similarity models** excel at learning these patterns from complete run-to-failure trajectories, unlike:
- **Survival models:** Ignore sensor data entirely
- **Degradation models:** Require simple monotonic Health Indicators

### 2. Censoring Policy: Skip vs Encode NaN

**`skip_censored` (default):**
- ✅ Prevents biased RUL predictions
- ✅ Simpler training loop
- ❌ Loses classification data from censored runs

**`encode_nan`:**
- ✅ Retains all classification data
- ❌ Requires mask handling in training loop
- Use when: Classification data is more valuable than RUL for censored runs

### 3. Timeline-Based Labeling

**Advantages:**
- Clear separation of concerns (generator → timeline, pipeline → labels)
- Supports both synthetic and real-world timelines
- Easy to validate independently (see `validate_timeline()`)
- Future-proof for CMMS integration

### 4. Additive Schema Versioning

**v1.2.0 only adds optional fields:**
- ✅ All v1.1.0 data remains valid
- ✅ No migration required for existing pipelines
- ✅ Gradual adoption path
- Tools can detect version via `schema_ver` field

### 5. PyTorch-Native Dataloader

**Why PyTorch over TensorFlow:**
- Project already uses PyTorch (assumed from structure)
- Easier integration with federated learning frameworks (Flower, PySyft)
- Explicit batch handling for multi-task learning

---

## 📈 Validation & Testing

### Linting
```bash
# All files pass flake8/pylint
✅ src/utils/labeling.py
✅ src/pipeline/rul_labeling.py
✅ src/data/dataloader.py
✅ src/scripts/gen_synth.py
```

### Unit Tests
```bash
pytest tests/ -v

======================== 50 passed in 12.3s ========================
```

### Integration Test (End-to-End)

```bash
# 1. Generate synthetic data
python -m src.scripts.gen_synth --out tmp_test --hours 1 --clients 1

# 2. Build windows
python -m src.pipeline.rul_labeling \
  --stream tmp_test/client_01/stream.jsonl \
  --timeline tmp_test/client_01/run_metadata.json \
  --out tmp_test/windows.parquet

# 3. Load and verify
python -c "
import pandas as pd
df = pd.read_parquet('tmp_test/windows.parquet')
print(f'Windows: {len(df)}')
print(f'Classes: {df.y_cls.nunique()}')
print(f'RUL range: [{df.y_rul.min():.2f}, {df.y_rul.max():.2f}]')
"
```

---

## 📝 Migration Guide (v1.1.0 → v1.2.0)

### For Existing Users

**No action required** if you don't need RUL features:
- All v1.1.0 data works with v1.2.0 validators
- Existing pipelines remain unchanged

**To adopt RUL features:**

1. **Update `gen_synth.py` usage** (already done, backward compatible):
   ```bash
   # Existing command still works:
   python -m src.scripts.gen_synth --out data --hours 10 --clients 5
   
   # New run_metadata.json files are automatically generated
   ```

2. **Use new RUL pipeline** for new experiments:
   ```bash
   python -m src.pipeline.rul_labeling \
     --stream data/client_01/stream.jsonl \
     --timeline data/client_01/run_metadata.json \
     --out data/client_01/windows.parquet
   ```

3. **Update training code** to use `RULDataset`:
   ```python
   # Old (classification only)
   from old_dataloader import Dataset
   dataset = Dataset(parquet_path)
   
   # New (multi-task)
   from src.data.dataloader import load_dataset_from_parquet
   dataset = load_dataset_from_parquet(parquet_path, task_mode="multi")
   ```

---

## 🎓 Best Practices

### 1. Censored Run Handling

**In production:**
- Most runs are censored (preventive maintenance)
- Use `censoring_policy="encode_nan"` to retain classification data
- Filter out NaN RUL samples in loss computation:
  ```python
  valid_mask = ~torch.isnan(y_rul)
  loss_rul = mse(y_rul_pred[valid_mask], y_rul[valid_mask])
  ```

### 2. RUL Time Units

**Use `seconds` for:**
- Short-lived faults (F7 tool breakage: 0-60 seconds)
- Debugging and development

**Use `hours` for:**
- Long-term faults (F1 bearing: 2-4 weeks)
- Production dashboards
- Business-friendly reporting

### 3. Timeline Validation

**Always validate timelines before training:**
```python
from src.utils.labeling import validate_timeline

is_valid, errors = validate_timeline(timeline)
if not is_valid:
    for error in errors:
        print(f"ERROR: {error}")
    raise ValueError("Invalid timeline")
```

### 4. Window Size Selection

**For RUL estimation:**
- Larger windows (2048+ samples) capture long-term trends
- Match window size to fault progression timescale
- Use overlapping windows (stride < window_size) for smooth RUL curves

---

## 🐛 Troubleshooting

### Issue: "No windows generated from stream"

**Cause:** Timeline doesn't overlap with stream timestamps

**Solution:**
1. Check timeline units (seconds vs milliseconds)
2. Verify stream has valid timestamps
3. Enable debug logging:
   ```python
   import logging
   logging.basicConfig(level=logging.DEBUG)
   ```

### Issue: "All RUL values are NaN"

**Cause:** Run is censored (no failure events)

**Solution:**
- Check `run_metadata.json` for `censored: true`
- Use `censoring_policy="skip_censored"` to exclude these
- Or handle NaN explicitly with validity masks

### Issue: "KeyError: Unknown fault label 'XYZ'"

**Cause:** Timeline contains label not in taxonomy

**Solution:**
1. Check `src/config/fault_taxonomy.json` for valid labels
2. Add aliases if needed:
   ```json
   "aliases": {"xyz": "F1"}
   ```
3. Ensure label strings match exactly (case-sensitive after normalization)

---

## 📚 References

1. **MathWorks (2023):** *Three Ways to Estimate Remaining Useful Life for Predictive Maintenance*  
   [Link](https://www.mathworks.com/help/predmaint/ug/remaining-useful-life-estimation-approaches.html)

2. **Lei et al. (2018):** *Machinery health prognostics: A systematic review from data acquisition to RUL prediction*  
   Mechanical Systems and Signal Processing, 104, 799-834.

3. **Saxena et al. (2008):** *Damage propagation modeling for aircraft engine run-to-failure simulation*  
   IEEE PHM Conference.

4. **PQ-FedPredict Documentation:**
   - `docs/rul_design.md` - Detailed RUL specification
   - `docs/fault-taxonomy.md` - 24-fault taxonomy
   - `docs/data-contract.md` - Schema documentation

---

## ✅ Deliverables Checklist

- [x] RUL design documentation (`docs/rul_design.md`)
- [x] Data contract v1.2.0 schemas (`schemas/v1.2.0/`)
- [x] Fault taxonomy configuration (`src/config/fault_taxonomy.json`)
- [x] Labeling utilities (`src/utils/labeling.py`)
- [x] Synthetic generator extension (`src/scripts/gen_synth.py`)
- [x] RUL windowing pipeline (`src/pipeline/rul_labeling.py`)
- [x] Multi-task dataloader (`src/data/dataloader.py`)
- [x] Schema validation v2 (`validate_batch_v2.py`)
- [x] Comprehensive test suite (50+ tests)
- [x] Implementation summary (this document)

---

## 🚀 Next Steps (Future Work)

### Phase 2: Model Integration
- [ ] Add RUL regression head to `src/models/cnn_bilstm.py`
- [ ] Implement multi-task loss in training loop
- [ ] Add RUL metrics to evaluation (MAE, RMSE, relative error)

### Phase 3: Real-World Integration
- [ ] CMMS timeline parser (convert maintenance logs → timelines)
- [ ] CNC event log processor (FANUC FOCAS, Siemens integration)
- [ ] Production deployment scripts

### Phase 4: Advanced Features
- [ ] Confidence intervals for RUL predictions
- [ ] Multi-fault RUL (separate RUL per fault mode)
- [ ] Transfer learning for new machine types

---

**Status:** ✅ All core components implemented and tested  
**Author:** Implemented by Claude Sonnet 4.5  
**Date:** 2025-11-29  
**Project Lead:** Eren Aydemir

