# PQ-FedPredict — sifirdan kurulum ve kullanim

Bu dokuman, depoyu yeni klonlayan bir kullanicinin PQ-FedPredict yiginini dakikalar icinde calistirabilmesi icin hazirlandi. Tum servisler Docker Compose ile gelir; gelistirme ve PoC ihtiyaclari icin varsayilan dev profili yeterlidir.

## 1) Mimarinin kisa ozeti
- ingestion-validator: FastAPI tabanli veri dogrulama ve drift izleme servisi (`/health`, `/validate`, `/validate_batch`).
- fl-server ve fl-client[1..3]: federated learning orkestrasyonu; model egitimini simule eden uc adet istemci.
- metrics-api: drift/health JSON end pointleri (`/health`, `/metrics`).
- mlflow: model calistirmalarinin kaydi ve artefakt deposu.
- dummy-publisher ve rs485-bridge: validatora sahte veri veya RS-485 kaynakli veri gondermek icin yardimci is parcaciklari.

## 2) Onkosullar
- Git, Docker Engine + Docker Compose v2 (yerel makinede calismak icin en az 8 GB RAM ve bos 8000, 8001, 8080, 5000 portlari).
- Internet gereksinimi yoktur; tum imajlar yerelde build edilir (mlflow haric).
- (Opsiyonel) Python 3.10+ ve `pip` gelistirme/test calistirmak icin.

## 3) Depoyu edinme
```bash
git clone <repo-url> fl_ws
cd fl_ws
```
Klonlanan ana kod `pq-fedpredict/` klasorundedir.

## 4) Ortam degiskenlerini ayarlama
```bash
cd pq-fedpredict
cp .env.example .env
cp .env ingestion-validator/.env   # top-level docker-compose.yml bu yolu okuyor
```
Temel duzenlemeler:
- `APP_ENV`: dev/prod secimi (Compose profili degil, servis davranisi icin).
- `TLS_ENABLED`: lokal gelistirmede false birak, prod icin true ve sertifika yollarini doldur.
- `SECRET_KEY`: prod ortaminda degistir.
- `MLFLOW_BACKEND_URI` ve `MLFLOW_ARTIFACT_ROOT`: ihtiyaca gore uzak DB/objeye yonlendirilebilir.
- FL ayarlari (`ROUNDS`, `NUM_CLIENTS`, `DIRICHLET_ALPHA`, `LOCAL_EPOCHS`, `LR`) FL davranisini kontrol eder.

## 5) Yigini ayaga kaldirma (dev)
```bash
cd /home/arifcan/Documents/fl_ws   # repo kokunden calistir
docker compose up --build
# veya pq-fedpredict klasorunden: make up
```
Basarili calisinca beklenen portlar:
- Validator API: http://localhost:8000/docs
- Metrics API: http://localhost:8001/health
- FL server: ws/http 8080 (loglari `docker logs -f fl-server`)
- MLflow UI: http://localhost:5000

Durdurmak icin: `docker compose down -v` (hacimleri de temizler).

## 6) Hizli dogrulama testi
Sağlik kontrolu:
```bash
curl http://localhost:8000/health
curl http://localhost:8001/health
```
Tek kayit dogrulama:
```bash
curl -X POST http://localhost:8000/validate \
  -H "Content-Type: application/json" \
  -d '{
        "schema": "v1.0.0/sensor_timeseries.schema.json",
        "data": [{
          "schema_ver": "dc/v1.0.0",
          "record_type": "sensor_timeseries",
          "site_id": "SITE01",
          "machine_id_mask": "ABC123",
          "subsystem": "spindle",
          "sensor_type": "temp",
          "unit": "C",
          "fs_hz": 1000,
          "ts": "2025-10-29T19:00:00Z",
          "seq": 1,
          "value": 32.5
        }]
      }'
```
Toplu dogrulama (hazir ornek):
```bash
curl -X POST \
  -F "schema=v1.0.0/sensor_timeseries.schema.json" \
  -F "file=@pq-fedpredict/ingestion-validator/data_samples/v1.0.0/clean/sample.jsonl" \
  http://localhost:8000/validate_batch
```
`rejects/` klasoru olusursa, hatali kayit aciklamalari burada tutulur.

## 7) Drift/health ve loglar
- Drift ve sistem durumu: `curl http://localhost:8001/metrics`
- FL/validator loglari: `docker logs -f fl-server`, `docker logs -f ingestion-validator`
- Dummy veri akisi: `docker logs -f ingestion-dummy-publisher`

## 8) Federated learning calistirma notlari
- Compose yigininda fl-server ve uc istemci baslar; turlere gore egitim ilerlemesi logdan izlenir.
- Ayrica manuel egitim denemesi icin: `cd pq-fedpredict && make train_local` (fl-server konteyneri uzerinden `src/train/train_local.py` calisir).
- Model/koşu kayitlari ve artefaktlar MLflow UI uzerinden gorulur.

## 9) Gelistirici deneyimi (istege bagli)
Yerelde test/lint calistirmak icin:
```bash
cd pq-fedpredict
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/pipeline tests/monitor tests/api -q
```
Kod stilini Makefile ile calistirmak icin: `make lint`.

## 10) Onemli klasorler
- `pq-fedpredict/ingestion-validator/`: validator servisi, drift yonetimi, RS-485 baglayicilari.
- `pq-fedpredict/src/`: FL sunucu/istemci kodu, izleme ve egitim araclari.
- `pq-fedpredict/schemas/v1.0.0/`: JSON Schema veri sozlesmeleri.
- `pq-fedpredict/docs/`: data-contract, drift testleri vb. aciklayici dokumanlar.
- `pq-fedpredict/docker/dev|prod/`: alternatif Compose tanimlari (dev: acik portlar; prod: nginx reverse-proxy).

## 11) Sik karsilasilan sorunlar
- Port cakismasi: 8000/8001/8080/5000 baska servis tarafindan kullaniliyorsa Compose baslamaz; ilgili portu bosaltin veya `docker-compose.yml` portlarini degistirin.
- `.env` bulunamadi hatasi: hem `pq-fedpredict/.env` hem `pq-fedpredict/ingestion-validator/.env` dosyalarinin var oldugundan emin olun.
- RS-485 donanimina erisim: `docker-compose.yml` icindeki `devices` satirlarini acin ve konteyneri `--privileged` modda calistirin (eger fiziksel adaptor bagliysa).
