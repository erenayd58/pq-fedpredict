# PQ-FedPredict: Post-Quantum Federated Predictive Maintenance

[![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Data Contract](https://img.shields.io/badge/data--contract-v1.1.0-brightgreen.svg)](docs/data-contract.md)

Production-ready CNC predictive maintenance system combining **federated learning**, **explainable AI**, and **post-quantum cryptography** for industrial-grade deployment.

---

## 📋 Overview

**PQ-FedPredict** addresses the challenge of multi-site CNC machine health monitoring while preserving data privacy and ensuring quantum-resistant security. The system supports **24 distinct failure modes** across 6 major subsystems, enabling early fault detection with explainable predictions.

### Key Features

- **🔧 24-Fault Taxonomy**: Comprehensive fault classification (F1-F24) covering spindle, tool, axis, coolant, hydraulic, and power subsystems
- **🔒 Federated Learning**: Privacy-preserving distributed training across 5+ clients with non-IID data support
- **🧠 Explainable AI**: SHAP, LIME, and Grad-CAM integration for transparent decision-making
- **🛡️ Post-Quantum Security**: Dilithium digital signatures (PoC) for model integrity verification
- **⚡ Edge Deployment**: Optimized TFLite models for Raspberry Pi 5 (<100ms inference, <2.5MB INT8)
- **📊 Production-Ready**: Docker containers, REST API, monitoring, and CI/CD pipelines

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    CENTRAL SERVER (Cloud/On-Prem)                │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  FL Server   │  │  XAI Engine  │  │  MLflow      │          │
│  │  (FedAvg/    │  │  (SHAP/LIME/ │  │  Tracking    │          │
│  │   FedProx)   │  │   Grad-CAM)  │  │              │          │
│  └──────┬───────┘  └──────────────┘  └──────────────┘          │
└─────────┼──────────────────────────────────────────────────────┘
          │ (Secure aggregation, TLS 1.3, optional PQ-crypto)
          │
    ┌─────┴─────┬─────────┬─────────┬─────────┐
    │           │         │         │         │
┌───▼───┐  ┌───▼───┐  ┌──▼────┐  ┌─▼─────┐  ┌▼──────┐
│CNC-1  │  │CNC-2  │  │CNC-3  │  │CNC-4  │  │CNC-5  │
│ Pi 5  │  │ Pi 5  │  │ Pi 5  │  │ Pi 5  │  │ Pi 5  │
│(Client│  │(Client│  │(Client│  │(Client│  │(Client│
│  #1)  │  │  #2)  │  │  #3)  │  │  #4)  │  │  #5)  │
└───────┘  └───────┘  └───────┘  └───────┘  └───────┘
   │          │          │          │          │
   └──────────┴──────────┴──────────┴──────────┘
        DAQ (triax accel, acoustic @ 6.4kHz+)
        RS-485 (PT100, pressure, PLC @ 1-10Hz)
```

### 3-Head Model Architecture

```python
Input: Time-series window (2048 samples × 6 channels)
  ↓
CNN Feature Extraction (Conv1D + BatchNorm + Dropout)
  ↓
BiLSTM Temporal Modeling (with Temporal Attention)
  ↓
┌─────────────┬──────────────┬──────────────┐
│ Subsystem   │   Fault      │     RUL      │
│   Head      │   Head       │    Head      │
│ (6-class)   │ (24-class)   │ (regression) │
└─────────────┴──────────────┴──────────────┘
  SPINDLE        F1-F24        Hours remaining
  TOOL           + HEALTHY     (0-100h)
  AXIS
  COOLANT
  HYDRAULIC
  POWER
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.12+**
- **TensorFlow 2.15+**
- **Docker 24.0+** (optional, for containers)
- **CUDA 11.8+** (optional, for GPU training)
- **Hardware**: 32GB RAM (64GB recommended), 100GB disk space

### Installation

```bash
# 1. Clone repository
git clone https://github.com/yourusername/pq-fedpredict.git
cd pq-fedpredict

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify installation
python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__}')"
```

### Generate Synthetic Data (24-Fault Taxonomy)

```bash
# Generate 50 hours of synthetic data across 5 clients
python src/scripts/gen_synth.py \
  --hours 50 \
  --clients 5 \
  --out experiments/dataset_50h \
  --seed 42

# Output: experiments/dataset_50h/
#   ├── client_01/ (10h per client)
#   ├── client_02/
#   ├── ...
#   └── synth_meta.json
```

### Build Dataset

```bash
# Process raw streams into windowed NPZ files
python -m src.pipeline.build_dataset \
  --config config/lab_config.yaml \
  --input experiments/dataset_50h \
  --output experiments/processed_50h
```

### Train Model (Centralized Baseline)

```bash
# Train CNN-BiLSTM model on combined data
python -m src.train.train_local \
  --data experiments/processed_50h \
  --config config/config.yaml \
  --epochs 50 \
  --output experiments/models/baseline
```

### Run Federated Learning

```bash
# Simulate 5-client federated training (FedAvg)
python -m src.fl.experiment_runner \
  --config config/fl_config.yaml \
  --dataset experiments/processed_50h \
  --strategy fedavg \
  --num_rounds 50 \
  --output experiments/fl_run_001
```

### Evaluate Model

```bash
# Comprehensive evaluation with metrics and plots
python -m src.train.evaluate \
  --model experiments/models/baseline/model.keras \
  --data experiments/processed_50h/test \
  --output experiments/eval_baseline
```

---

## 📊 24-Fault Taxonomy

| Subsystem  | Faults | Codes    | Criticality | Examples                          |
|------------|--------|----------|-------------|-----------------------------------|
| SPINDLE    | 6      | F1-F6    | HIGH/CRITICAL | Bearing faults, imbalance, motor overload |
| TOOL       | 4      | F7-F10   | CRITICAL    | Breakage, wear, looseness, ATC jam |
| AXIS       | 6      | F11-F16  | HIGH        | Servo overload, screw wear, position error |
| COOLANT    | 3      | F17-F19  | MEDIUM      | Pump failure, blockage, contamination |
| HYDRAULIC  | 3      | F20-F22  | MEDIUM/HIGH | Pressure drop, leak, valve stuck |
| POWER      | 2      | F23-F24  | HIGH        | Voltage fluctuation, phase imbalance |

**Total**: 24 failure modes + 1 HEALTHY class

📚 **Full taxonomy**: See [docs/fault-taxonomy.md](docs/fault-taxonomy.md)

---

## 🔍 Explainable AI (XAI)

### SHAP Global Importance

```bash
python -m src.xai.shap_explainer \
  --model experiments/models/baseline/model.keras \
  --data experiments/processed_50h/test \
  --output experiments/xai/shap
```

### LIME Local Explanation

```bash
python -m src.xai.lime_explainer \
  --model experiments/models/baseline/model.keras \
  --sample experiments/processed_50h/test/sample_F2_critical.npz \
  --output experiments/xai/lime
```

### Grad-CAM Visualization

```bash
python -m src.xai.gradcam \
  --model experiments/models/baseline/model.keras \
  --data experiments/processed_50h/test \
  --output experiments/xai/gradcam
```

---

## 🛡️ Post-Quantum Security (PoC)

### Generate Key Pair

```bash
python -m src.security.pq_sign generate \
  --output keys/dilithium_keypair.json
```

### Sign Model Weights

```bash
python -m src.security.pq_sign sign \
  --model experiments/models/baseline/model.keras \
  --key keys/dilithium_keypair.json \
  --output experiments/models/baseline/model.sig
```

### Verify Signature

```bash
python -m src.security.pq_sign verify \
  --model experiments/models/baseline/model.keras \
  --signature experiments/models/baseline/model.sig \
  --key keys/dilithium_keypair.json
```

**Note**: PQ-crypto is **PoC mode** for research purposes. Production systems should use TLS 1.3 + ECDSA.

---

## ⚡ Edge Deployment (Raspberry Pi 5)

### Convert to TFLite

```bash
python deploy/edge/tflite/export.py \
  --model experiments/models/baseline/model.keras \
  --output deploy/edge/models/model.tflite
```

### Quantize Model (INT8)

```bash
python deploy/edge/tflite/quantize.py \
  --model deploy/edge/models/model.tflite \
  --calibration_data experiments/processed_50h/test \
  --output deploy/edge/models/model_int8.tflite
```

**Result**: ~2.5 MB model, <100ms inference on Raspberry Pi 5

### Deploy to Raspberry Pi 5

```bash
# Copy deployment package to Pi
scp -r deploy/edge/ pi@raspberrypi:/home/pi/pq-fedpredict/

# SSH into Pi and run agent
ssh pi@raspberrypi
cd /home/pi/pq-fedpredict/edge
python agent.py --config config.yaml
```

---

## 🐳 Docker Deployment

### Build Containers

```bash
# Training container (GPU support)
docker build -f deploy/docker/Dockerfile.train -t pq-fedpredict:train .

# Inference API
docker build -f deploy/docker/Dockerfile.inference -t pq-fedpredict:api .

# Raspberry Pi 5 (ARM64)
docker build -f deploy/docker/Dockerfile.pi -t pq-fedpredict:edge-pi .
```

### Run with Docker Compose

```bash
docker-compose -f deploy/docker/docker-compose.yml up -d
```

**Services**:
- `fl-server`: Federated learning coordinator
- `fl-client-01` to `fl-client-05`: Simulated clients
- `mlflow-server`: Experiment tracking UI (port 5000)
- `tensorboard`: Visualization (port 6006)
- `xai-dashboard`: Explainability UI (port 8501)
- `inference-api`: REST API (port 8000)

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| [📋 Fault Taxonomy](docs/fault-taxonomy.md) | Complete 24-fault descriptions, signatures, and features |
| [📝 Data Contract v1.1.0](docs/data-contract.md) | JSON schema specifications and validation rules |
| [🏗️ Implementation Plan](docs/pq-f-32cf44-9a618c58.plan.md) | 14-week development roadmap and milestones |
| [🔬 Labor Benchmark](docs/labor_bench.md) | Performance targets and evaluation criteria |

---

## 🎯 Performance Targets

### Model Performance
- **F1-weighted**: ≥0.88
- **Recall (critical faults)**: ≥0.95 (F2, F7, F11-F13, F20, F23)
- **RUL MAE**: ≤20 hours

### Federated Learning
- **Convergence**: <50 rounds
- **Client fairness**: std dev <0.05
- **Communication efficiency**: <10 MB/round

### Edge Deployment
- **Inference latency**: <100ms (Raspberry Pi 5), <50ms (Jetson Nano)
- **Model size**: <50MB (FP32), <2.5MB (INT8)
- **Memory footprint**: <512MB RAM

---

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Development Setup

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run linters
black src/ tests/
isort src/ tests/
flake8 src/ tests/

# Run tests
pytest tests/ --cov=src --cov-report=html
```

---

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

---

## 📞 Support & Contact

- **Issues**: [GitHub Issues](https://github.com/yourusername/pq-fedpredict/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/pq-fedpredict/discussions)
- **Email**: [your.email@domain.com](mailto:your.email@domain.com)

---

## 🙏 Acknowledgments

- **TUSAŞ AI Center**: Project sponsorship and domain expertise
- **TensorFlow Team**: Open-source ML framework
- **NIST PQC**: Post-quantum cryptography standards
- **Community**: Open-source contributors and researchers

---

## 📖 Citation

If you use this work in your research, please cite:

```bibtex
@software{pq_fedpredict_2025,
  title={PQ-FedPredict: Post-Quantum Federated Predictive Maintenance for CNC Machines},
  author={Aydemir, Eren and Contributors},
  year={2025},
  url={https://github.com/yourusername/pq-fedpredict}
}
```

---

**Version**: 1.0.0  
**Last Updated**: 2025-11-29  
**Status**: ✅ Production Ready

