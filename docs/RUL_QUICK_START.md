# RUL Pipeline Quick Start

**5-Minute Guide to Remaining Useful Life (RUL) Estimation in PQ-FedPredict**

---

## 🎯 What is RUL?

**Remaining Useful Life (RUL)** = Time from now until the next failure event.

Example: If a bearing shows early wear signs today and will fail in 14 days, RUL = 14 days (336 hours).

---

## 🚀 Three-Step Workflow

### Step 1: Generate Data with Timelines

```bash
python -m src.scripts.gen_synth \
  --out experiments/rul_quickstart \
  --hours 5 \
  --clients 2 \
  --seed 42 \
  --label-source single_fault:F1
```

**What this does:**
- Creates synthetic sensor data for 2 clients
- Each client runs for 2.5 hours
- Injects F1 fault (Bearing Outer Race Fault)
- **NEW:** Generates `run_metadata.json` with failure timeline

**Output:**
```
experiments/rul_quickstart/
├── client_01/
│   ├── stream.jsonl          # Raw sensor data
│   ├── timeline.json          # Time intervals with labels
│   └── run_metadata.json      # RUL-ready: includes failure events
└── client_02/
    └── ...
```

---

### Step 2: Build Labeled Windows

```bash
python -m src.pipeline.rul_labeling \
  --stream experiments/rul_quickstart/client_01/stream.jsonl \
  --timeline experiments/rul_quickstart/client_01/run_metadata.json \
  --out experiments/rul_quickstart/client_01/windows.parquet \
  --window-size 0.32 \
  --hop-size 0.08
```

**What this does:**
- Reads sensor stream (6 channels @ 6400Hz)
- Slides 0.32-second windows (2048 samples) with 0.08s hop
- For each window:
  - Computes `y_cls` (fault class: 0=HEALTHY, 1=F1, ..., 24=F24)
  - Computes `y_rul` (time to failure in seconds)
- Saves to Parquet for fast loading

**Output:** `windows.parquet` with ~40,000 labeled windows

---

### Step 3: Load and Train

```python
from src.data.dataloader import load_dataset_from_parquet, create_multitask_batch
from torch.utils.data import DataLoader

# Load dataset
dataset = load_dataset_from_parquet(
    "experiments/rul_quickstart/client_01/windows.parquet",
    task_mode="multi",        # Both classification + RUL
    normalize=True            # Z-score normalization
)

# Create dataloader
dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    collate_fn=create_multitask_batch  # Handles NaN RUL values
)

# Training loop
for batch in dataloader:
    X = batch["X"]              # (32, 6, 2048) - sensor windows
    y_cls = batch["y_cls"]      # (32,) - fault classes
    y_rul = batch["y_rul"]      # (32,) - RUL values
    mask = batch["rul_valid_mask"]  # (32,) - False where RUL is NaN
    
    # Your model forward pass
    y_cls_pred, y_rul_pred = model(X)
    
    # Classification loss
    loss_cls = cross_entropy(y_cls_pred, y_cls)
    
    # RUL loss (only valid samples)
    loss_rul = mse(y_rul_pred[mask], y_rul[mask])
    
    # Combined loss
    loss = loss_cls + 0.5 * loss_rul
    
    # ... backward pass ...
```

---

## 📊 Understanding the Data

### Window Structure

Each window in `windows.parquet` contains:

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `X` | (6, 2048) array | Multi-channel sensor data | Vibration, current, temp, etc. |
| `y_cls` | int | Fault class (0-24) | 0=HEALTHY, 1=F1, ... |
| `y_rul` | float | Remaining time to failure (seconds) | 3600.0 = 1 hour left |
| `t_center` | float | Window center timestamp (ms) | 1700000005000.0 |
| `label_str` | str | Human-readable label | "F1" or "HEALTHY" |
| `window_id` | str | Unique identifier | "a3c5e..." |

### Example Timeline

```json
{
  "timeline_seconds": [
    [0.0,   600.0,  "healthy"],  // First 10 minutes: normal
    [600.0, 9000.0, "F1"]        // Next 2.3 hours: F1 fault until failure
  ],
  "failure_events": [
    {
      "ts_start": "2023-11-15T10:10:00Z",
      "fault_label": "F1"
    }
  ]
}
```

**For a window at t=300s (5 min):**
- `y_cls = 0` (HEALTHY, from timeline)
- `y_rul = 300s` (failure at 600s, so 600 - 300 = 300s left)

**For a window at t=5000s (83 min):**
- `y_cls = 1` (F1, from timeline)
- `y_rul = 4000s` (failure at 9000s, so 9000 - 5000 = 4000s left)

---

## 🎛️ Key Parameters

### Window Size & Hop

```bash
--window-size 0.32    # 0.32s = 2048 samples @ 6400Hz
--hop-size 0.08       # 0.08s = 512 samples (75% overlap)
```

**Guidelines:**
- **Larger windows:** Better for long-term trends (bearing degradation)
- **Smaller hop:** More windows, smoother RUL curves
- **Default (0.32s/0.08s):** Good starting point for most faults

### Censoring Policy

```bash
--censoring-policy skip_censored    # Default: exclude healthy-only runs
--censoring-policy encode_nan       # Include all, mark censored as NaN
```

**When to use `encode_nan`:**
- You want classification data from all runs
- You have many preventive maintenance events (censored)
- You're willing to handle NaN in training loop

**When to use `skip_censored`:**
- You only care about run-to-failure data
- Simpler training code (no NaN handling)

### Time Units

```bash
--time-unit seconds    # Default: RUL in seconds
--time-unit hours      # RUL in hours (for long-term faults)
```

**Recommendation:**
- Use `hours` for bearing/screw faults (weeks of degradation)
- Use `seconds` for tool breakage (minutes to failure)

---

## 🧪 Testing Your Setup

### Quick Sanity Check

```python
import pandas as pd

# Load windows
df = pd.read_parquet("experiments/rul_quickstart/client_01/windows.parquet")

print(f"Total windows: {len(df)}")
print(f"Fault classes: {df['y_cls'].unique()}")
print(f"RUL range: [{df['y_rul'].min():.1f}, {df['y_rul'].max():.1f}] seconds")
print(f"Censored samples: {df['y_rul'].isna().sum()}")

# Plot RUL over time
import matplotlib.pyplot as plt
plt.figure(figsize=(12, 4))
plt.scatter(df['t_center'] / 1000.0, df['y_rul'], alpha=0.3, s=1)
plt.xlabel("Time (seconds)")
plt.ylabel("RUL (seconds)")
plt.title("RUL Degradation Trajectory")
plt.show()
```

**Expected Output:**
```
Total windows: 39487
Fault classes: [0 1]           # HEALTHY and F1
RUL range: [0.0, 8640.0] seconds
Censored samples: 0
```

**Plot:** Should show a descending curve from ~9000s to 0s as the fault progresses.

---

## 🐛 Common Issues

### "No windows generated"

**Problem:** Timeline doesn't overlap with stream timestamps.

**Fix:**
```bash
# Check timeline range
python -c "
import json
with open('experiments/rul_quickstart/client_01/run_metadata.json') as f:
    data = json.load(f)
    print('Timeline:', data['timeline_seconds'])
"
```

### "KeyError: 'y_rul'"

**Problem:** Using old windowing pipeline without RUL.

**Fix:** Use `src.pipeline.rul_labeling` instead of `src.pipeline.windowing`.

### "All RUL values are NaN"

**Problem:** Run is censored (no failure).

**Fix:** 
- Check `run_metadata.json` for `"censored": true`
- Generate data with failures: `--label-source single_fault:F1`
- Or use `--censoring-policy encode_nan` and handle NaN in training

---

## 📚 Next Steps

1. **Multi-Client Training:**
   ```bash
   # Process all clients
   for client in client_01 client_02; do
       python -m src.pipeline.rul_labeling \
         --stream experiments/rul_quickstart/$client/stream.jsonl \
         --timeline experiments/rul_quickstart/$client/run_metadata.json \
         --out experiments/rul_quickstart/$client/windows.parquet
   done
   ```

2. **Multi-Task Model:**
   - See `docs/RUL_IMPLEMENTATION_SUMMARY.md` for training loop examples
   - Combine classification + RUL losses
   - Use validity masks for censored samples

3. **Evaluation:**
   - Classification: F1-score, per-class recall
   - RUL: MAE (Mean Absolute Error), RMSE
   - Business metric: False negative rate for critical faults

---

## 📖 Full Documentation

- **`docs/rul_design.md`**: Complete RUL specification and methodology
- **`docs/RUL_IMPLEMENTATION_SUMMARY.md`**: Detailed implementation guide
- **`docs/fault-taxonomy.md`**: 24-fault taxonomy reference

---

**Happy RUL Modeling!** 🎯

For questions or issues, see the troubleshooting section or check the full documentation.

