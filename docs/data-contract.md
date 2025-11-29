---
title: PQ-FedPredict Data Contract v1.1.0
version: 1.1.0
status: draft
author: Eren Aydemir
last_updated: 2025-11-29
changelog: |
  v1.1.0 (2025-11-29):
    - 24 arıza türü desteği (F1-F24)
    - Hierarchical labeling (subsystem + fault)
    - Ek alanlar: operating_mode, spindle_rpm, axis_id, process_id
    - event_group, failure_mode_code, subsystem_label
---

# Data Contract v1.1.0 — 24 Arıza Türü Desteği

## 1) Kapsam ve Kayıt Türleri

* Kapsam: CNC tezgâhları için sensör zaman serileri + olay/alarm logları + bakım kayıtları + makine meta verisi. Amaç: **24 arıza türünü sistematik yönetmek** ve veri gizliliğini koruyarak arıza öngörüsü (PdM) eğitim/validasyon akışını standardize etmek. (FL/Edge ve güvenlik iskeletiyle uyumlu.) 
* Kayıt türleri:

  1. `sensor_timeseries` (ham akış veya pencere bazlı özet),
  2. `event_log` (alarm/NC/MCM olayları),
  3. `maintenance_log` (bakım/onarım),
  4. `machine_metadata` (sabit bilgiler).
* Şema versiyonu etiketi: `dc/v1.1.0` (semver; v1.0.0'dan geriye uyumlu). 

## 2) Genel Kurallar

* **Zaman damgası**: UTC ISO-8601 (`ts`), milisaniye çözünürlük. Üretim gizliliği için opsiyonel **relatif zaman**: `t0_origin` + `ts_rel_ms`. 
* **Kimlikler**: `site_id` açık, `machine_id_mask` (mühürlü eşleme tablosu; gerçek ID saklanır), `operator_id` **yok** (PII çıkar). 
* **Sensör adlandırma** (Tarık’la hizalı): `subsystem`∈{`spindle`,`axisX`,`axisY`,`axisZ`,`hydraulic`,`coolant`}, `sensor_type`∈{`accel`,`current`,`temp`,`acoustic`}, `channel`∈{`x`,`y`,`z`,`a1`…}. Birim/örnekleme aralığı ve toleranslar zorunlu. 
* **Aktarım**: MQTT/OPC-UA yayın konvansiyonu + SFTP/VPN batch. RBAC + TLS; prod’da TLS on, dev’de TLS off profili.  
* **Kabul**: Dummy ve gerçek örnekler **%100 schema-valid**, invalid kayıtlar gerekçesiyle `rejects/` klasörüne. 

## 3) JSON Schema (çekirdek alanlar) — sensor_timeseries v1.1.0

Aşağıdaki JSON Schema, hem MQTT/OPC-UA mesaj gövdeleri hem de SFTP ile toplanan satır-kayıtlar için geçerli çekirdek alanları tanımlar. **v1.1.0'da 24 arıza yönetimi için yeni alanlar eklendi.**

```json
{
  "$id": "https://pqfed.local/dc/v1.1.0/sensor_timeseries.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "PQ-FedPredict Sensor Timeseries v1.1.0",
  "type": "object",
  "required": ["schema_ver","record_type","site_id","machine_id_mask","subsystem",
               "sensor_type","unit","fs_hz","ts","seq","value"],
  "properties": {
    "schema_ver": {"const": "dc/v1.1.0"},
    "record_type": {"const": "sensor_timeseries"},
    "site_id": {"type": "string", "minLength": 1},
    "machine_id_mask": {"type": "string", "pattern": "^[A-Z0-9]{6,12}$"},
    "subsystem": {"type": "string", "enum": ["spindle","axisX","axisY","axisZ","hydraulic","coolant"]},
    "sensor_type": {"type": "string", "enum": ["accel","current","temp","acoustic"]},
    "channel": {"type": "string"},
    "unit": {"type": "string"}, 
    "fs_hz": {"type": "number", "exclusiveMinimum": 0},
    "ts": {"type": "string", "format": "date-time"},
    "ts_rel_ms": {"type": "integer", "minimum": 0},
    "seq": {"type": "integer", "minimum": 0}, 
    "value": {"type": "number"},
    "qos_flag": {"type": "integer", "minimum": 0, "maximum": 2}, 
    "quality": {"type": "string", "enum": ["good","uncertain","bad"]},
    "window_id": {"type": "string"},
    
    // ✅ YENİ (v1.1.0): 24 Arıza Yönetimi için Ek Alanlar
    "operating_mode": {
      "type": "string",
      "enum": ["idle", "cutting", "rapid", "finishing", "tool_change"],
      "description": "Makine çalışma modu (spindle/tool arızaları için kritik)"
    },
    "spindle_rpm": {
      "type": "number",
      "minimum": 0,
      "maximum": 24000,
      "description": "Anlık spindle hızı (bearing fault freq hesabı için)"
    },
    "axis_id": {
      "type": "string",
      "enum": ["X", "Y", "Z", "A", "B", "C", "spindle"],
      "description": "Hangi eksen (axis arızalarını ayırmak için)"
    },
    "process_id": {
      "type": "string",
      "description": "İşlenen parça tipi veya NC program no (opsiyonel)"
    },
    
    "meta": {
      "type": "object",
      "properties": {
        "range": {"type": "string"},
        "resolution_bits": {"type": "integer", "minimum": 8},
        "calibration_rev": {"type": "string"},
        "firmware_rev": {"type": "string"},
        "load": {"type": "number"},
        "rpm": {"type": "number"},
        "time_since_failure": {"type": "number"},
        "operating_mode": {"type": "string"},
        "label_hint": {"type": "string"},
        
        // ✅ YENİ: Hierarchical labeling
        "subsystem_label": {
          "type": "string",
          "enum": ["SPINDLE", "TOOL", "AXIS", "COOLANT", "HYDRAULIC", "POWER"]
        },
        "fault_label": {
          "type": "string",
          "pattern": "^(F([1-9]|1[0-9]|2[0-4])|HEALTHY)$",
          "description": "F1-F24 arıza kodu veya HEALTHY"
        }
      },
      "additionalProperties": false
    }
  },
  "additionalProperties": false
}
```

**Notlar (alan kısıtları):**

* `accel` için önerilen **fs**: 6.4–12.8 kHz (triax spindle housing), **unit**: `m/s^2` veya `g`.
* `current` için **fs**: 2–5 kHz (hat akımı; MCSA analizine uygun).
* `temp` için **fs**: 1–2 Hz (PT100/1000), **unit**: `°C`.
* `acoustic` için **fs**: 24–48 kHz (PoC), **unit**: `Pa` veya `au`.
  Bu aralıklar Tarık’ın S1 adaylarıyla uyumludur ve PdM literatürüyle makul örnekleme bölgelerini örtüşür.  

## 4) JSON Schema — event_log v1.1.0 (Alarm/NC/MCM)

```json
{
  "$id": "https://pqfed.local/dc/v1.1.0/event_log.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "PQ-FedPredict Event Log v1.1.0",
  "type": "object",
  "required": ["schema_ver","record_type","site_id","machine_id_mask","event_source","event_code","severity","start_ts"],
  "properties": {
    "schema_ver": {"const": "dc/v1.1.0"},
    "record_type": {"const": "event_log"},
    "site_id": {"type":"string"},
    "machine_id_mask": {"type":"string","pattern":"^[A-Z0-9]{6,12}$"},
    "event_source": {"type":"string","enum":["NC","PLC","SCADA","MCM","OPCUA"]},
    "event_code": {"type":"string"},
    "severity": {"type":"string","enum":["info","warn","error","critical"]},
    "message": {"type":"string"},
    "start_ts": {"type":"string","format":"date-time"},
    "end_ts": {"type":"string","format":"date-time"},
    "linked_window_ids": {"type":"array","items":{"type":"string"}},
    
    // ✅ YENİ (v1.1.0): 24 Arıza Taxonomy Desteği
    "event_group": {
      "type": "string",
      "enum": ["SPINDLE", "AXIS", "TOOL", "COOLANT", "HYDRAULIC", "POWER", "GENERAL"],
      "description": "Olayın hangi subsystem grubuna ait olduğu"
    },
    "failure_mode_code": {
      "type": "string",
      "pattern": "^(F([1-9]|1[0-9]|2[0-4])|HEALTHY)$",
      "description": "F1-F24 failure taxonomy ile uyumlu kod"
    },
    "subsystem_label": {
      "type": "string",
      "enum": ["SPINDLE", "TOOL", "AXIS", "COOLANT", "HYDRAULIC", "POWER"],
      "description": "Hierarchical labeling için subsystem seviyesi"
    }
  },
  "additionalProperties": false
}
```

Bu kayıtlar, etiketleme/ground-truth eşleştirmesi için sensör pencereleriyle ilişkilendirilir. (Sprint-1 hedeflerinden biri.) 

## 5) JSON Schema — maintenance_log v1.1.0

```json
{
  "$id": "https://pqfed.local/dc/v1.1.0/maintenance_log.schema.json",
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "PQ-FedPredict Maintenance Log v1.1.0",
  "type": "object",
  "required": ["schema_ver","record_type","site_id","machine_id_mask","maint_type","action","start_ts"],
  "properties": {
    "schema_ver": {"const":"dc/v1.1.0"},
    "record_type": {"const":"maintenance_log"},
    "site_id": {"type":"string"},
    "machine_id_mask": {"type":"string"},
    "maint_type": {"type":"string","enum":["planned","unplanned","condition_based"]},
    "action": {"type":"string"},
    "part_code": {"type":"string"},
    "result": {"type":"string","enum":["success","partial","failed"]},
    "start_ts": {"type":"string","format":"date-time"},
    "end_ts": {"type":"string","format":"date-time"},
    
    // ✅ YENİ (v1.1.0): Root Cause ve Subsystem Bilgisi
    "affected_subsystem": {
      "type": "string",
      "enum": ["spindle", "axis", "coolant", "hydraulic", "electric", "pneumatic"],
      "description": "Bakımın hangi subsystem'i etkilediği"
    },
    "root_cause": {
      "type": "string",
      "description": "Bakım mühendisi tarafından belirlenen kök neden (opsiyonel)"
    },
    "failure_mode_confirmed": {
      "type": "string",
      "pattern": "^F([1-9]|1[0-9]|2[0-4])$",
      "description": "Bakım sonrası onaylanmış arıza kodu (F1-F24)"
    }
  },
  "additionalProperties": false
}
```

Bu log, “etiket” yerine geçer; ör. rulman değişimi öncesi pencereler “fault-precursor” kabul edilebilir. 

## 6) Parquet/CSV (pencere özetleri) — önerilen kolonlar

Pencere bazlı özellik çıkarımı için (ML boru hattı uyumu):

* `window_id, site_id, machine_id_mask, subsystem, sensor_type, channel, unit, fs_hz, window_start_ts, window_end_ts, n_samples, mean, std, rms, kurtosis, peak, bandpower_[f1_f2]...` (proje gerektikçe genişler). 

## 7) MQTT/OPC-UA yayın haritası (örnek)

* MQTT Topic:

  ```
  /site/{site_id}/machine/{machine_id_mask}/{subsystem}/{sensor_type}/{channel}/data
  /site/{site_id}/machine/{machine_id_mask}/{subsystem}/{sensor_type}/{channel}/meta (retained)
  ```
* OPC-UA Node:

  ```
  Objects/Machines/{machine_id_mask}/{subsystem}/{sensor_type}/{channel}/Data
  Objects/Machines/{machine_id_mask}/{subsystem}/{sensor_type}/{channel}/Meta
  ```
* QoS=1, 1 sn pencere → “chunk” segmentasyonu, `sequence_id` ve timebase senkronu. (Tarık S1 kabul kriterleriyle uyumlu.) 

## 8) Geçerlilik (Validator) ve Reject Politikası

* Arif’in **Ingestion Validator** servisi: JSON Schema doğrulama + alan bazlı tip/ölçek/fs kontrolleri; hatalı kayıt `rejects/` altına “sebep” ile düşer. Dummy batch’lerin %100’ü valid olmalı. 
* Örnek hatalar: `unit` uyuşmazlığı, `fs_hz` sınır dışı, zaman geri akışı, eksik zorunlu alan.

## 9) Anonimleştirme & PII Politikası

* `machine_id_mask` tek yönlü map; gerçek kimlikler ayrı kasada.
* `operator_id` ve kişisel PII **toplanmaz**. Tarihler opsiyonel relatifleştirilir (`ts_rel_ms`).
* Olay mesajında PII varsa maskeleme kuralı zorunlu. (Saha gizlilik beklentisi + Sprint-1 güvenlik iskeleti.)  

## 10) Güvenlik ve Erişim

* Taşıma: SFTP/VPN batch; MQTT/OPC-UA’da TLS (prod), RBAC; secrets için `.env.example` + Vault/Keyring şablonları.
* Model paketleri ve FL güncellemeleri için imza/doğrulama yolu, ileri fazlarda PQ-crypto PoC (Kyber/Dilithium) ile bütünleşir.  

## 11) Kabul Kriterleri (Sprint-1 DoD ile hizalı)

* **Data Contract v1** yayın + örnek CSV/Parquet.
* 10 dakikalık örnek veriyle uçtan uca: okuma → pencereleme → özellik → eğitim provası.
* Teknik onay (TUSAŞ mentör) + “reject log” örnekleri. 

---

# Örnek Payload’lar

**MQTT payload (tek örnek, accel-X):**

```json
{
  "schema_ver": "dc/v1.0.0",
  "record_type": "sensor_timeseries",
  "site_id": "SITE_A",
  "machine_id_mask": "MCH12A",
  "subsystem": "spindle",
  "sensor_type": "accel",
  "channel": "x",
  "unit": "m/s^2",
  "fs_hz": 12800,
  "ts": "2025-10-12T11:15:30.123Z",
  "seq": 102345,
  "value": 0.812,
  "quality": "good",
  "meta": {"range": "±50 g", "resolution_bits": 24, "calibration_rev": "C1.2"}
}
```

**Event log (NC alarm):**

```json
{
  "schema_ver": "dc/v1.0.0",
  "record_type": "event_log",
  "site_id": "SITE_A",
  "machine_id_mask": "MCH12A",
  "event_source": "NC",
  "event_code": "ALM_2312",
  "severity": "warn",
  "message": "Spindle vibration high",
  "start_ts": "2025-10-12T11:15:34.000Z",
  "linked_window_ids": ["w_20251012_111530_111531"]
}
```

**Pencere özeti (CSV başlıkları):**
`window_id,site_id,machine_id_mask,subsystem,sensor_type,channel,unit,fs_hz,window_start_ts,window_end_ts,n_samples,rms,kurtosis,bandpower_1k_5k,...`

---

## CI & Rejects Doğrulama Sistemi (v1.0.0)

### 🎯 Amaç

Toplanan veya paylaşılan her verinin **Data Contract v1.0.0** kurallarına %100 uyumlu olmasını sağlamak.
CI (Continuous Integration) iş akışı ve yerel doğrulama sistemi, şemaya uymayan her kaydı otomatik olarak tespit eder ve `rejects/` klasörüne kaydeder.

---


### 🧠 Doğrulama Mantığı (Özet)

```python
validate_jsonl("data_samples/v1.0.0/clean/sensor_timeseries_ok.jsonl", expect_fail=False)
validate_jsonl("data_samples/v1.0.0/clean/event_log_ok.jsonl", expect_fail=False)
validate_jsonl("data_samples/v1.0.0/clean/maintenance_log_ok.jsonl", expect_fail=False)
validate_jsonl("data_samples/v1.0.0/dirty/sensor_timeseries_bad.jsonl", expect_fail=True)
```

**Kurallar:**

* ✅ `clean` veri setleri eksiksiz geçmeli.
* ❌ `dirty` veri setleri en az bir hata içermeli (reject mekanizmasını test eder).
* Tüm sonuçlar hem terminal çıktısında hem de `rejects/` klasöründe kayıt altına alınır.

---

### 📄 Örnek Reject Log Çıktısı

**Dosya:** `rejects/sensor_timeseries_bad_1728741299234_L1.json`

```json
{
  "file": "data_samples/v1.0.0/dirty/sensor_timeseries_bad.jsonl",
  "line": 1,
  "reason": "'fs_hz' is a required property",
  "record": {
    "schema_ver": "dc/v1.0.0",
    "record_type": "sensor_timeseries",
    "site_id": "SITE_A",
    "machine_id_mask": "MCH12A",
    "subsystem": "spindle",
    "sensor_type": "accel",
    "unit": "m/s^2",
    "ts": "2025-10-12T11:15:30.123Z",
    "seq": 2,
    "value": 0.72
  }
}
```

Bu örnekte, `fs_hz` alanı eksik olduğu için kayıt otomatik olarak reddedilmiştir.

---

### 🔄 Sürekli Entegrasyon (GitHub Actions)

`.github/workflows/validate.yml`

```yaml
name: Data Contract Doğrulama
on: [push, pull_request]
jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: '3.12' }
      - run: pip install jsonschema
      - name: Toplu Doğrulama Çalıştır
        run: python validate_batch.py
```

**Çalışma prensibi:**
Her commit veya PR sonrasında GitHub otomatik olarak validator betiğini çalıştırır.
Eğer herhangi bir veri dosyası Data Contract kurallarını ihlal ederse, CI işlemi “fail” durumuna düşer ve hangi dosyada hangi satırda hata olduğu açıkça belirtilir.

---

### ✅ Kazanımlar

* **Veri bütünlüğü garantisi:** Hatalı veya eksik alan içeren kayıtlar eğitim setine dâhil edilmez.
* **İzlenebilirlik:** Her hata için neden, satır ve kayıt bilgisi loglarda saklanır.
* **Otomasyon:** Şema değişikliği veya veri formatı hataları CI süreciyle otomatik yakalanır.
* **Şeffaflık:** Doğrulama logları tüm ekip ve mentorlar tarafından görülebilir; kalite güvencesi belgelidir.

---

### 🧭 Sürüm Takibi

* **Mevcut versiyon: `dc/v1.1.0`** (24 arıza desteği ile güncellenmiş)
* **Önceki versiyon: `dc/v1.0.0`** (6 arıza, geriye uyumlu)
* Validator otomatik olarak her iki versiyonu da destekler.
* Migration script: `scripts/migrate_v1_0_to_v1_1.py`

**v1.1.0 Değişiklikleri:**
- ✅ 24 arıza türü taxonomy (F1-F24)
- ✅ Hierarchical labeling (subsystem + fault)
- ✅ `sensor_timeseries`: operating_mode, spindle_rpm, axis_id, process_id
- ✅ `event_log`: event_group, failure_mode_code, subsystem_label
- ✅ `maintenance_log`: affected_subsystem, root_cause, failure_mode_confirmed

---

# “Neyin Ne Olduğu” — Öğretici Kısım

**1) Neden Data Contract?**
Aynı veriyi Tarık (edge) → Arif (ingestion/ML) → Sen (iş onayı/TUSAŞ) arasında hatasız ve izlenebilir taşımak için ortak dil/kurallardır. Şema; sensör adları, birimler, örnekleme, güvenlik/anonimleştirme ve kabul kriterlerini netler. Sprint-1’in kalbidir; diğer sprintlerin (modelleme, FL, Edge) zeminini oluşturur. 

**2) Zorunlu Alanlar ne işe yarar?**

* `site_id`, `machine_id_mask`: Kaynağı izler, PII’yi korur.
* `subsystem/sensor_type/channel`: Sinyalin nereden geldiğini standardize eder (modelde kanal-bazlı analiz/ablation için kritik). 
* `unit/fs_hz`: Fiziksel anlam ve örnekleme tutarlılığı; yanlış birim/fs modelde hataya yol açar. Tarık’ın tolerans tabloları validator’da kural olarak işler.  
* `ts/seq`: Senkronizasyon ve paket sırası.
* `value`: Anlık ölçüm; pencereleme tarafında özetlenir.

**3) Neden pencere (window) özeti tutuyoruz?**
Eğitim/validasyon performansı, pencere bazlı özelliklerle artar (RMS, band power, vs.). Pencere-olay eşlemesi (alarm/bakım) etiketlemeyi mümkün kılar. 

**4) Event/Bakım loglarının rolü?**
Model “gerçeği” görmez; olay/bakım logları “öncül belirti” pencerelerini işaretler (ör. rulman değişimi öncesi titreşim artışı). Böylece zayıf-denetimli/yarı-denetimli stratejiler de mümkün olur. 

**5) Güvenlik ve Anonimlik neden bu aşamada?**
Veri paylaşım kanalı, erişim rolleri ve PII politikası sprint-1’de netleşmezse, ileride gerçek veri geldiğinde durursun. Üstelik Arif’in TLS/RBAC iskeleti ve ileride PQ-crypto PoC ile zincir tamamlanır. 

**6) Tarık-Arif entegrasyonu nasıl çalışıyor?**

* Tarık sensör/fs/birim ve topic/node şemasını veriyor → **dummy** yayın bu şemayı taklit ediyor.
* Arif validator mikroservisi ile gelen akışı şemaya göre doğruluyor, hatalıyı `rejects/`a atıyor → MLflow’da ilk eğitim provasını yapıyor.  

**7) Kabul (DoD) nasıl ölçülür?**

* Dummy batch %100 valid, invalidler gerekçeli `rejects/`.
* 10 dakikalık veriyle uçtan uca akış + ilk metrikler.
* TUSAŞ teknik onayı (iş/anonimlik/güvenlik). 

**8) Neden bu sensör/fs aralıkları?**
Spindle/eksende **titreşim** (kHz), hat akımı (kHz), sıcaklık (Hz), akustik (yüksek kHz) — literatürde erken arıza belirtilerini yakalamada etkin; Tarık’ın bench kısıtlarıyla sahaya uyumlu.  

---
