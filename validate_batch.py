# validate_batch.py
import json
import pathlib
import time

from jsonschema import ValidationError, validate

schemas_dir = pathlib.Path("schemas/v1.0.0")
schemas = {
    "sensor_timeseries": json.load(
        open(schemas_dir / "sensor_timeseries.schema.json", encoding="utf-8")
    ),
    "event_log": json.load(
        open(schemas_dir / "event_log.schema.json", encoding="utf-8")
    ),
    "maintenance_log": json.load(
        open(schemas_dir / "maintenance_log.schema.json", encoding="utf-8")
    ),
}

rejects_dir = pathlib.Path("rejects")
rejects_dir.mkdir(exist_ok=True)


def validate_jsonl(path, expect_fail=False):
    failed_any = False
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            rtype = rec.get("record_type")
            try:
                validate(rec, schemas[rtype])
            except (ValidationError, KeyError) as e:
                failed_any = True
                reason = str(e).split("\n", 1)[0]
                stamp = int(time.time() * 1000)
                out = rejects_dir / f"{pathlib.Path(path).stem}_{stamp}_L{i}.json"
                json.dump(
                    {"file": str(path), "line": i, "reason": reason, "record": rec},
                    open(out, "w", encoding="utf-8"),
                    ensure_ascii=False,
                    indent=2,
                )
                print(f"[{path}] line {i} FAIL -> {reason}  -> saved {out.name}")
    if expect_fail:
        assert failed_any, f"{path} içinde hata bekleniyordu ama yok."
        print(f"✅ {path} beklenen şekilde HATA verdi.")
    else:
        assert not failed_any, f"{path} içinde beklenmeyen hata(lar) var."
        print(f"✅ {path} tamamen GEÇTİ.")


# Clean hepsi geçmeli:
validate_jsonl("data_samples/v1.0.0/clean/sensor_timeseries_ok.jsonl", False)
validate_jsonl("data_samples/v1.0.0/clean/event_log_ok.jsonl", False)
validate_jsonl("data_samples/v1.0.0/clean/maintenance_log_ok.jsonl", False)

# Dirty dosya en az bir hata vermeli:
validate_jsonl("data_samples/v1.0.0/dirty/sensor_timeseries_bad.jsonl", True)
