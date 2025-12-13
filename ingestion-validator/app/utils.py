import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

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


def write_reject(
    sample: Dict[str, Any],
    errors: List[Dict[str, Any]],
    filename: str,
    line: int,
    rejects_path: Path,
) -> None:
    """Append a single JSONL entry for the invalid sample."""
    rejects_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().isoformat()
    normalized_errors: List[Dict[str, Any]] = []
    for err in errors or [{}]:
        if isinstance(err, dict):
            normalized_errors.append(
                {
                    "code": err.get("code")
                    or err.get("validator")
                    or "validation_error",
                    "field": err.get("field") or err.get("path") or "",
                    "reason": err.get("reason")
                    or err.get("message")
                    or "Validation error",
                }
            )
        else:
            normalized_errors.append(
                {
                    "code": "validation_error",
                    "field": "",
                    "reason": str(err),
                }
            )

    record = {
        "rejected_at": timestamp,
        "filename": filename,
        "line": line,
        "errors": normalized_errors,
        "sample": sample,
    }

    with rejects_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_rejects(
    invalid_records,
    path: str = None,
    default_filename: str = "inline_request",
) -> str:
    """
    Geçersiz kayıtları .env’de tanımlı REJECT_PATH altına timestamp ile yazar.
    Eğer path parametresi verilmezse settings.REJECT_PATH kullanılır.
    """
    reject_root = Path(path or settings.REJECT_PATH)
    reject_root.mkdir(parents=True, exist_ok=True)

    ts = time.strftime("%Y%m%d-%H%M%S")
    file_path = reject_root / f"rejects_{ts}.jsonl"

    for idx, rec in enumerate(invalid_records, start=1):
        sample = rec.get("record", {})
        errors = rec.get("errors", [])
        filename = rec.get("filename", default_filename)
        line = rec.get("line", idx)
        write_reject(sample, errors, filename, line, file_path)

    return str(file_path)
