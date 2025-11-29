## PQ-FedPredict Konfigurasyonlari

Bu dizin, boru hattinin tum evrelerinde kullanilan temel ayarlari tutar. Varsayilan dosya `config/lab_config.yaml` olarak kullanilir.

### Alanlar

- `window_size`: Her pencerenin ornek sayisi (`windowing.py` ile uyumlu).
- `stride`: Ardisik pencereler arasindaki kayma (ornek cinsinden).
- `fs_hz`: Hedef ornekleme frekansi (Hz).
- `channels`: Pencereleme sirasina gore kanal adlari.
- `resample_strategy`: Kanal veya prefix bazli yeniden ornekleme yontemi (`linear` veya `zoh`).
  - Beklenen anahtarlar: `accel`, `acoustic`, `current`, `temp`, `default`.
- `reject_on_jitter`: `True` ise jitter toleransini asan pencereler reddedilir.
- `jitter_tolerance_ms`: Jitter ust limiti (milisaniye).

### Ornek Sablon

```yaml
# config/lab_config.yaml
window_size: 2048
stride: 1024
fs_hz: 6400
channels:
  - accel_x
  - accel_y
  - accel_z
  - current
  - temp
  - acoustic
resample_strategy:
  accel: linear
  acoustic: linear
  current: zoh
  temp: zoh
  default: linear
reject_on_jitter: true
jitter_tolerance_ms: 50.0
```

### Kullanim

- Python uzerinden yukleme:

```python
from src.pipeline.windowing import load_cfg
cfg = load_cfg("config/lab_config.yaml")
```

- `src/scripts/gen_synth.py` icindeki `load_cfg` cagri yapisi ile birebir uyumludur.

### Ipucalari

- Kanal adlari `windowing.py` ve `writer.py` icindeki tanimlarla birebir eslesmelidir.
- Ornekleme frekansini (`fs_hz`) degistirirken kalite esikleri (`jitter_tolerance_ms`) ile birlikte guncelleyin.
