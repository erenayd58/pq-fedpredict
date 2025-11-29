# RUL & Failure Labeling Strategy (Industrial, Similarity-Based)

**Version:** 1.0  
**Date:** 2025-11-29  
**Project:** PQ-FedPredict  
**Status:** Active

---

## 📋 Overview

This document defines the **Remaining Useful Life (RUL)** estimation and labeling strategy for the PQ-FedPredict project, following an industrial-grade **similarity-based modeling** approach as described in MathWorks' "Three Ways to Estimate Remaining Useful Life for Predictive Maintenance."

---

## 🎯 RUL Definition

> **RUL (Remaining Useful Life)** = time from the center of a given window (`t_center`) until the next failure event (`t_fail`) for that subsystem.

### Mathematical Formulation

For a window with:
- `t_start`: window start timestamp
- `t_end`: window end timestamp
- `t_center = (t_start + t_end) / 2`: window center timestamp
- `t_fail`: timestamp of the next unplanned downtime or mandatory component replacement event

The RUL is computed as:

```
RUL = max(0, t_fail - t_center)
```

**Units:** Seconds (or hours, as configured)

**Domain:** Non-negative real numbers: `RUL ∈ [0, ∞)`

---

## 🔬 Similarity Model Approach

### Three RUL Modeling Families

According to the MathWorks article, there are three main approaches to RUL estimation:

1. **Survival Models**
   - Use only failure times (no sensor data)
   - Based on statistical distributions (Weibull, exponential)
   - Example: Reliability engineering, warranty analysis
   - **Limitation:** Cannot incorporate condition monitoring data

2. **Degradation Models**
   - Model a single Health Indicator (HI) trend over time
   - Predict when HI crosses a failure threshold
   - Example: Bearing vibration RMS trending
   - **Limitation:** Requires clear monotonic degradation signal

3. **Similarity Models** ⭐ **(Our Approach)**
   - Leverage complete run-to-failure trajectories from similar machines
   - Use multi-sensor sequences as degradation signatures
   - Match current state to historical patterns to estimate RUL
   - **Advantage:** Handles complex, non-monotonic degradation with multiple sensors

### Why Similarity Models for CNC Predictive Maintenance?

- **Multi-sensor fusion:** CNC machines have acceleration, current, temperature, acoustic sensors
- **Complex failure modes:** 24 distinct fault types with different degradation patterns
- **Non-monotonic trends:** Many faults exhibit intermittent or non-linear progression
- **Deep learning strength:** CNN-BiLSTM models excel at learning temporal patterns from sequences

### PQ-FedPredict Implementation

We implement a **deep-learning version of similarity modeling**:

1. **Training Data:** Run-to-failure trajectories (synthetic now, real later) with labeled windows
2. **Model Architecture:** CNN-BiLSTM with dual heads:
   - **Classification head:** 25-class softmax (HEALTHY + F1-F24)
   - **Regression head:** Continuous RUL prediction
3. **Inference:** Given a window sequence, the model:
   - Identifies the fault mode (if any)
   - Estimates time remaining until failure
   - Improves accuracy as more data is observed (sequence extension)

---

## 🏷️ Labeling Strategy

### Window-Level Labels

Each windowed sample contains:

1. **`y_cls` (Classification Label):**
   - Integer fault class: `0` = HEALTHY, `1` = F1, ..., `24` = F24
   - Resolved from the timeline at `t_center`
   - Used for supervised fault classification

2. **`y_rul` (Regression Label):**
   - Continuous RUL value in seconds: `max(0, t_fail - t_center)`
   - Used for supervised RUL regression
   - Special cases:
     - **Censored runs** (see below): `NaN` or excluded
     - **Post-failure windows:** `RUL = 0`

### Timeline-Based Labeling

Each synthetic or real run has a **timeline** defining fault states over time:

```python
timeline_seconds = [
    [0.0,   9.0,   "healthy"],  # Healthy operation
    [9.0,  180.0,  "F1"]        # F1 (Bearing Outer Race Fault) until failure
]
```

For each window:
1. Compute `t_center` (midpoint timestamp)
2. Look up `label_str` from timeline at `t_center`
3. Map `label_str` → `y_cls` using fault taxonomy
4. Compute `y_rul = t_fail - t_center` if failure event exists

### Handling Censored Runs

**Censored run:** A run that did not reach failure (e.g., preventive maintenance, test ended early, still operational).

**Policy:** Configurable via `censoring_policy` parameter:

- **`skip_censored` (default):**
  - Do NOT include censored windows in the RUL training dataset
  - Still usable for classification training (fault mode is known)
  - Prevents biased RUL predictions (model would learn incorrect "infinite" RUL)

- **`encode_nan`:**
  - Include censored windows with `y_rul = NaN`
  - Training loop must skip NaN samples when computing RUL loss
  - Allows using all data for classification while selectively masking RUL

**In production:** Most real-world runs are censored (machines don't always run to failure). Use historical failure records to identify true failure events.

---

## 🔄 Pipeline Architecture

### Data Flow

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. Synthetic Generator (gen_synth.py)                          │
│    - Generates sensor streams (stream.jsonl)                    │
│    - Emits timelines with failure events (run_metadata.json)    │
└────────────────┬────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ 2. Windowing & Labeling Pipeline (src/pipeline/rul_labeling.py)│
│    - Loads stream.jsonl + timeline                              │
│    - Slides windows with configurable hop                       │
│    - Resolves (y_cls, y_rul) for each window                    │
│    - Outputs: windows.parquet with labeled samples              │
└────────────────┬────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ 3. Dataloader (src/data/dataloader.py)                         │
│    - Reads windows.parquet                                      │
│    - Batches: {X, y_cls, y_rul}                                 │
│    - Splits: train/val/test                                     │
└────────────────┬────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ 4. Training Loop (src/train/train_local.py)                    │
│    - Multi-task loss: L_total = w_cls*L_cls + w_rul*L_rul      │
│    - Ignores NaN RUL samples in regression loss                 │
│    - Logs metrics: F1-score (cls), MAE (rul)                    │
└─────────────────────────────────────────────────────────────────┘
```

### Timeline Sources

**Synthetic (Current):**
- Generated by `gen_synth.py` using failure models
- Deterministic fault injection with known timings
- `timeline.json` or `run_metadata.json` per client

**Real-World (Future):**
- CMMS (Computerized Maintenance Management System) records
- CNC alarm/event logs (FANUC FOCAS, Siemens Sinumerik)
- Production/quality logs (scrap parts, rework)
- Manual maintenance reports

**Conversion:** Real data → standardized timeline format → same pipeline

---

## 📊 Multi-Task Learning Architecture

### Model Heads

```
                    ┌──────────────────┐
                    │  Input Window X  │
                    │  (C×W samples)   │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │   CNN Layers     │
                    │  (feature maps)  │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  BiLSTM Layers   │
                    │ (temporal deps)  │
                    └────────┬─────────┘
                             │
                ┌────────────┴────────────┐
                │                         │
       ┌────────▼─────────┐     ┌────────▼─────────┐
       │ Classification   │     │  RUL Regression  │
       │   Head (25)      │     │    Head (1)      │
       └────────┬─────────┘     └────────┬─────────┘
                │                         │
         y_cls (softmax)           y_rul (linear)
```

### Loss Function

```python
L_cls = CrossEntropyLoss(y_cls_pred, y_cls_true)

# Mask out NaN RUL samples
valid_mask = ~torch.isnan(y_rul_true)
L_rul = MeanSquaredError(y_rul_pred[valid_mask], y_rul_true[valid_mask])

L_total = w_cls * L_cls + w_rul * L_rul
```

**Default Weights:**
- `w_cls = 1.0` (classification is primary)
- `w_rul = 0.5` (RUL as auxiliary task)

**Rationale:**
- Multi-task learning improves generalization
- Fault classification is critical for actionable alerts
- RUL adds maintenance planning capability

---

## ✅ Validation & Quality Metrics

### Classification Metrics
- **Per-class Recall:** ≥0.80 for all 24 faults
- **Weighted F1-Score:** ≥0.88
- **Critical faults (F2, F7, F11-F13, F20, F23):** Recall ≥0.95

### RUL Metrics
- **MAE (Mean Absolute Error):** ≤20 hours for critical stage (RUL < 50 hours)
- **RMSE (Root Mean Squared Error):** ≤30 hours overall
- **Relative Error:** ≤25% for RUL > 10 hours

### Data Quality Checks
- Timeline integrity: no overlapping failure events
- Timestamp monotonicity: `t_fail > t_start` for all windows
- Label consistency: `y_cls` matches timeline at `t_center`

---

## 🚀 Usage Example

### Command-Line Interface

```bash
# Generate synthetic data with RUL metadata
python -m src.scripts.gen_synth \
  --out experiments/rul_test \
  --hours 10 \
  --clients 3 \
  --seed 42 \
  --label-source multi_fault

# Build windowed dataset with RUL labels
python -m src.pipeline.rul_labeling \
  --stream experiments/rul_test/client_01/stream.jsonl \
  --timeline experiments/rul_test/client_01/run_metadata.json \
  --out experiments/rul_test/client_01/windows.parquet \
  --window-size 2048 \
  --hop-size 512 \
  --censoring-policy skip_censored

# Train multi-task model
python -m src.train.train_local \
  --data experiments/rul_test \
  --task multi \
  --loss-weights 1.0 0.5
```

### Python API

```python
from src.pipeline.rul_labeling import build_windows_from_stream
from src.utils.labeling import load_fault_taxonomy

taxonomy = load_fault_taxonomy()

df_windows = build_windows_from_stream(
    stream_jsonl_path="client_01/stream.jsonl",
    timeline_json_path="client_01/timeline.json",
    window_size_s=0.32,  # 0.32s @ 6400Hz = 2048 samples
    hop_size_s=0.08,     # 512 samples stride
    fault_taxonomy=taxonomy,
    censoring_policy="skip_censored"
)

# df_windows columns: [X, y_cls, y_rul, t_center, subsystem, operating_mode, ...]
print(df_windows.head())
```

---

## 📚 References

1. **MathWorks (2023):** *Three Ways to Estimate Remaining Useful Life for Predictive Maintenance*  
   [Link](https://www.mathworks.com/help/predmaint/ug/remaining-useful-life-estimation-approaches.html)

2. **Lei et al. (2018):** *Machinery health prognostics: A systematic review from data acquisition to RUL prediction*  
   Mechanical Systems and Signal Processing, 104, 799-834.

3. **Saxena et al. (2008):** *Damage propagation modeling for aircraft engine run-to-failure simulation*  
   IEEE PHM Conference.

4. **Ramasso & Saxena (2014):** *Performance benchmarking and analysis of prognostic methods*  
   International Journal of Prognostics and Health Management.

---

**Author:** Eren Aydemir  
**Last Updated:** 2025-11-29  
**Status:** ✅ READY FOR IMPLEMENTATION

