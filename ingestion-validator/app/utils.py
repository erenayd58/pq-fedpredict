import json
import time
import os
from pathlib import Path
from app.config import settings  # .env üzerinden ayarları çekmek için


def load_schema(schema_rel_path: str) -> dict:
    """
    Verilen şema dosyasını .env’de tanımlanan SCHEMA_PATH’e göre yükler.
    Örnek: v1.0.0/sensor_reading.json
    """
    base_path = Path(__file__).parent / "schemas"

    if schema_rel_path.startswith("v1.0.0/"):
        schema_file = base_path / schema_rel_path
    else:
        schema_file = base_path / "v1.0.0" / schema_rel_path

    if not schema_file.exists():
        raise FileNotFoundError(f"Schema not found: {schema_file}")

    with open(schema_file, "r", encoding="utf-8") as f:
        return json.load(f)


def write_rejects(invalid_records, path: str = None) -> str:
    """
    Geçersiz kayıtları .env’de tanımlı REJECT_PATH altına timestamp ile yazar.
    Eğer path parametresi verilmezse settings.REJECT_PATH kullanılır.
    """
    reject_root = Path(path or settings.REJECT_PATH)
    reject_root.mkdir(parents=True, exist_ok=True)

    ts = time.strftime("%Y%m%d-%H%M%S")
    file_path = reject_root / f"rejects_{ts}.jsonl"

    with open(file_path, "w", encoding="utf-8") as f:
        for r in invalid_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return str(file_path)
