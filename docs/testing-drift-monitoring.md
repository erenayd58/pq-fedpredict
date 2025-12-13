# Drift ve Anomaly Monitoring Servisi - Test Kılavuzu

Bu doküman, drift monitoring ve metrics API servislerinin nasıl test edileceğini açıklar.

## Gereksinimler

Testleri çalıştırmak için aşağıdaki paketlerin yüklü olması gerekir:

```bash
pip install numpy pytest fastapi httpx requests
```

**Not:** `numpy` zaten `requirements.txt` içinde mevcut. `fastapi`, `httpx` ve `requests` paketlerini manuel olarak eklemeniz gerekebilir.

## Test Dosyaları

### 1. Unit Testler

#### `tests/monitor/test_drift.py`
- PSI hesaplama testleri
- KL divergence hesaplama testleri
- `DriftResult` dataclass testleri
- `DriftMonitor` sınıfı testleri

#### `tests/api/test_metrics.py`
- `/health` endpoint testleri
- `/metrics` endpoint testleri
- `update_drift_state()` fonksiyon testleri
- `update_component_status()` fonksiyon testleri
- Entegrasyon testleri

### 2. Manuel Test Scripti

#### `scripts/test_drift_manual.py`
- Drift monitoring'in manuel testi
- Metrics API endpoint'lerinin manuel testi
- Tam entegrasyon testi

## Testleri Çalıştırma

### Unit Testleri Çalıştırma

Tüm testleri çalıştırmak için:

```bash
# Proje kök dizininden
cd pq-fedpredict
pytest tests/monitor/ tests/api/ -v
```

Sadece drift testlerini çalıştırmak için:

```bash
pytest tests/monitor/test_drift.py -v
```

Sadece API testlerini çalıştırmak için:

```bash
pytest tests/api/test_metrics.py -v
```

Belirli bir test sınıfını çalıştırmak için:

```bash
pytest tests/monitor/test_drift.py::TestPSIComputation -v
```

### Manuel Test Scripti

1. **Metrics API sunucusunu başlatın** (bir terminalde):

```bash
cd pq-fedpredict
uvicorn src.api.metrics:app --host 0.0.0.0 --port 8000
```

2. **Manuel test scriptini çalıştırın** (başka bir terminalde):

```bash
cd pq-fedpredict
python scripts/test_drift_manual.py
```

**Not:** API sunucusu çalışmıyorsa, script sadece drift monitoring testlerini çalıştırır ve API testlerini atlar.

## Test Senaryoları

### 1. PSI Hesaplama Testleri

- ✅ Aynı dağılımlar için PSI = 0
- ✅ Benzer dağılımlar için küçük PSI değerleri
- ✅ Farklı dağılımlar için büyük PSI değerleri
- ✅ Boş array'ler için hata kontrolü
- ✅ Sabit değerler için PSI = 0
- ✅ Özel bin sayıları ve aralıkları

### 2. KL Divergence Testleri

- ✅ Aynı dağılımlar için KL = 0
- ✅ Benzer dağılımlar için küçük KL değerleri
- ✅ Farklı dağılımlar için büyük KL değerleri
- ✅ Boş array'ler için hata kontrolü
- ✅ Sabit değerler için KL = 0
- ✅ Özel bin sayıları

### 3. DriftMonitor Testleri

- ✅ Başlatma testleri
- ✅ Drift tespiti (drift var/yok)
- ✅ Özel threshold'lar
- ✅ Özel bin sayıları
- ✅ Liste ve numpy array girdileri
- ✅ Sonuç takibi (`last_result`)

### 4. Metrics API Testleri

- ✅ `/health` endpoint yapısı ve içeriği
- ✅ `/metrics` endpoint yapısı ve içeriği
- ✅ Drift durumu güncellemeleri
- ✅ Component status güncellemeleri
- ✅ Sistem sağlık durumu (healthy/degraded)

### 5. Entegrasyon Testleri

- ✅ Tam workflow: monitor -> update state -> check endpoints
- ✅ Component status güncellemeleri ve health endpoint

## Örnek Test Çıktısı

### Unit Test Çıktısı

```
tests/monitor/test_drift.py::TestPSIComputation::test_psi_identical_distributions PASSED
tests/monitor/test_drift.py::TestPSIComputation::test_psi_similar_distributions PASSED
tests/monitor/test_drift.py::TestPSIComputation::test_psi_different_distributions PASSED
...
tests/api/test_metrics.py::TestHealthEndpoint::test_health_endpoint_returns_200 PASSED
tests/api/test_metrics.py::TestMetricsEndpoint::test_metrics_endpoint_returns_200 PASSED
...
```

### Manuel Test Script Çıktısı

```
============================================================
PQ-FedPredict Drift Monitoring - Manual Test Script
============================================================

============================================================
Testing Drift Monitoring
============================================================
Baseline: mean=0.012, std=0.998
Created monitor for feature: vibration_rms
Thresholds: PSI=0.25, KL=0.5

Test 1: Checking similar distribution (no drift expected)...
  PSI: 0.0234
  KL Divergence: 0.0123
  Drift detected: False

Test 2: Checking different distribution (drift expected)...
  PSI: 2.3456
  KL Divergence: 4.5678
  Drift detected: True
```

## API Endpoint'lerini Manuel Test Etme

### curl ile Test

```bash
# Health endpoint
curl http://localhost:8000/health

# Metrics endpoint
curl http://localhost:8000/metrics
```

### Python ile Test

```python
import requests

# Health check
response = requests.get("http://localhost:8000/health")
print(response.json())

# Metrics
response = requests.get("http://localhost:8000/metrics")
print(response.json())
```

## Beklenen Davranışlar

### PSI Değerleri

- **PSI < 0.1**: Çok küçük değişim, drift yok
- **0.1 ≤ PSI < 0.25**: Küçük değişim, dikkat edilmeli
- **PSI ≥ 0.25**: Önemli drift, aksiyon gerekli

### KL Divergence Değerleri

- **KL < 0.1**: Çok benzer dağılımlar
- **0.1 ≤ KL < 0.5**: Orta seviye farklılık
- **KL ≥ 0.5**: Önemli farklılık, drift tespit edildi

### API Endpoint Yanıtları

**/health:**
```json
{
  "service": "pq-fedpredict",
  "version": "0.1.0",
  "status": "healthy" | "degraded",
  "components": {
    "ingestion": "ok" | "degraded" | "error" | "unknown",
    "validator": "ok" | "degraded" | "error" | "unknown",
    "fl_server": "ok" | "degraded" | "error" | "unknown"
  },
  "last_update": "2024-01-01T12:00:00Z"
}
```

**/metrics:**
```json
{
  "service": "pq-fedpredict",
  "version": "0.1.0",
  "healthy": true | false,
  "drift": {
    "feature": "vibration_rms" | null,
    "psi": 0.3,
    "kl_divergence": 0.6,
    "psi_threshold": 0.25,
    "kl_threshold": 0.5,
    "has_drift": true | false
  },
  "components": {...},
  "last_update": "2024-01-01T12:00:00Z"
}
```

## Sorun Giderme

### Testler çalışmıyor

1. Gerekli paketlerin yüklü olduğundan emin olun:
   ```bash
   pip install numpy pytest fastapi httpx requests
   ```

2. Python path'inin doğru olduğundan emin olun:
   ```bash
   export PYTHONPATH="${PYTHONPATH}:$(pwd)"
   ```

### API sunucusu bağlantı hatası

- Sunucunun çalıştığından emin olun: `uvicorn src.api.metrics:app --host 0.0.0.0 --port 8000`
- Port'un kullanılabilir olduğundan emin olun: `netstat -an | grep 8000`
- Firewall ayarlarını kontrol edin

### Import hataları

- Proje kök dizininden çalıştırdığınızdan emin olun
- `src` dizininin Python path'inde olduğundan emin olun

## Sonraki Adımlar

1. ✅ Unit testleri çalıştırın
2. ✅ Manuel test scriptini çalıştırın
3. ✅ API endpoint'lerini curl veya browser ile test edin
4. ✅ Gerçek veri ile drift monitoring'i test edin
5. ✅ Component status güncellemelerini entegre edin

