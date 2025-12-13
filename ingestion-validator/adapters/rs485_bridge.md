### RS-485 Köprü Servisi (Sprint 2)

Bu servis, saha tarafındaki RS-485 hattından (veya Tarık tarafından geliştirilen dış `.exe` programından)
gelen ham sensör verisini **CipperNova / PQ-FedPredict Data Contract v1.0.0** formatına çevirir ve
`ingestion-validator` servisine HTTP üzerinden iletir.

Akış:

1. RS-485 hattından ham satır okunur (örneğin: `timestamp;machine;window;I_a;I_b;...`).
2. `adapters/rs485_bridge.py` içindeki `parse_raw_line()` fonksiyonu, bu satırı
   `timestamp`, `machine_id_mask`, `window_id`, `signals` alanlarına map eder.
3. Üretilen payload, `schema: v1.0.0/sensor_timeseries.schema.json` ile birlikte
   `POST /validate` endpoint'ine gönderilir.
4. `ingestion-validator`, Data Contract'a uymayan kayıtları `rejects/` klasörüne atar,
   uyan kayıtları FL/ML hattına geçirir.

> NOT: `parse_raw_line()` fonksiyonu şu anda sadece iskelet halindedir.
> Gerçek ham veri formatı Tarık'tan alındıktan sonra bu fonksiyon,
> Tarık'ın verdiği format dokümanına göre güncellenecektir.
