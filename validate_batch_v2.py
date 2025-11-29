# validate_batch_v2.py
"""
Extended validation script supporting both v1.1.0 and v1.2.0 schemas.

This script validates JSONL files against the appropriate schema version
and is backward compatible with existing v1.0.0 and v1.1.0 data.
"""
import json
import pathlib
import time
from typing import Dict, Optional

from jsonschema import ValidationError, validate

# Detect available schema versions
AVAILABLE_VERSIONS = []
schemas_base = pathlib.Path("schemas")

if (schemas_base / "v1.0.0").exists():
    AVAILABLE_VERSIONS.append("v1.0.0")
if (schemas_base / "v1.1.0").exists():
    AVAILABLE_VERSIONS.append("v1.1.0")
if (schemas_base / "v1.2.0").exists():
    AVAILABLE_VERSIONS.append("v1.2.0")

print(f"Available schema versions: {AVAILABLE_VERSIONS}")

# Load all available schemas
schemas_by_version: Dict[str, Dict[str, dict]] = {}

for version in AVAILABLE_VERSIONS:
    schemas_dir = schemas_base / version
    version_schemas = {}

    for schema_file in [
        "sensor_timeseries.schema.json",
        "event_log.schema.json",
        "maintenance_log.schema.json",
    ]:
        schema_path = schemas_dir / schema_file
        if schema_path.exists():
            with open(schema_path, encoding="utf-8") as f:
                version_schemas[schema_file.replace(".schema.json", "")] = json.load(f)

    schemas_by_version[version] = version_schemas
    print(f"Loaded {len(version_schemas)} schemas for {version}")

rejects_dir = pathlib.Path("rejects")
rejects_dir.mkdir(exist_ok=True)


def detect_schema_version(record: dict) -> Optional[str]:
    """
    Detect schema version from record.

    Args:
        record: JSON record

    Returns:
        Detected version string (e.g., "v1.2.0") or None
    """
    schema_ver = record.get("schema_ver", "")

    # Map schema_ver field to version directory
    if schema_ver == "dc/v1.2.0":
        return "v1.2.0"
    elif schema_ver == "dc/v1.1.0":
        return "v1.1.0"
    elif schema_ver in {"dc/v1.0.0", "v1.0.0", "1.0.0"}:
        return "v1.0.0"

    # Default to latest if not specified
    if AVAILABLE_VERSIONS:
        return AVAILABLE_VERSIONS[-1]

    return None


def validate_jsonl(path, expect_fail=False, force_version: Optional[str] = None):
    """
    Validate JSONL file against appropriate schema version.

    Args:
        path: Path to JSONL file
        expect_fail: If True, expect at least one validation error
        force_version: Optional version to force (e.g., "v1.2.0")
    """
    failed_any = False
    stats = {"total": 0, "passed": 0, "failed": 0, "by_version": {}}

    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue

            stats["total"] += 1

            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                failed_any = True
                stats["failed"] += 1
                reason = f"JSON decode error: {str(e)}"
                stamp = int(time.time() * 1000)
                out = rejects_dir / f"{pathlib.Path(path).stem}_{stamp}_L{i}.json"
                json.dump(
                    {"file": str(path), "line": i, "reason": reason, "record": None},
                    open(out, "w", encoding="utf-8"),
                    ensure_ascii=False,
                    indent=2,
                )
                print(f"[{path}] line {i} FAIL -> {reason}  -> saved {out.name}")
                continue

            # Detect or use forced version
            version = force_version or detect_schema_version(rec)

            if version not in schemas_by_version:
                failed_any = True
                stats["failed"] += 1
                reason = f"Unsupported schema version: {version}"
                stamp = int(time.time() * 1000)
                out = rejects_dir / f"{pathlib.Path(path).stem}_{stamp}_L{i}.json"
                json.dump(
                    {"file": str(path), "line": i, "reason": reason, "record": rec},
                    open(out, "w", encoding="utf-8"),
                    ensure_ascii=False,
                    indent=2,
                )
                print(f"[{path}] line {i} FAIL -> {reason}  -> saved {out.name}")
                continue

            # Track version usage
            stats["by_version"][version] = stats["by_version"].get(version, 0) + 1

            # Get record type and validate
            rtype = rec.get("record_type")

            try:
                schemas = schemas_by_version[version]
                if rtype not in schemas:
                    raise KeyError(
                        f"No schema for record_type '{rtype}' in version {version}"
                    )

                validate(rec, schemas[rtype])
                stats["passed"] += 1

            except (ValidationError, KeyError) as e:
                failed_any = True
                stats["failed"] += 1
                reason = str(e).split("\n", 1)[0]
                stamp = int(time.time() * 1000)
                out = rejects_dir / f"{pathlib.Path(path).stem}_{stamp}_L{i}.json"
                json.dump(
                    {
                        "file": str(path),
                        "line": i,
                        "reason": reason,
                        "record": rec,
                        "version": version,
                    },
                    open(out, "w", encoding="utf-8"),
                    ensure_ascii=False,
                    indent=2,
                )
                print(
                    f"[{path}] line {i} FAIL ({version}) -> {reason}  -> saved {out.name}"
                )

    # Print summary
    print(f"\n=== Validation Summary for {path} ===")
    print(f"Total records: {stats['total']}")
    print(f"Passed: {stats['passed']}")
    print(f"Failed: {stats['failed']}")
    print(f"Versions used: {stats['by_version']}")

    if expect_fail:
        assert failed_any, f"{path} expected to have errors but passed all validation."
        print(f"✅ {path} correctly failed validation as expected.")
    else:
        assert (
            not failed_any
        ), f"{path} had {stats['failed']} unexpected validation error(s)."
        print(f"✅ {path} passed all validation checks.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate JSONL files against schemas")
    parser.add_argument("files", nargs="*", help="JSONL files to validate")
    parser.add_argument("--version", help="Force schema version (e.g., v1.2.0)")
    parser.add_argument(
        "--expect-fail", action="store_true", help="Expect validation failures"
    )

    args = parser.parse_args()

    if args.files:
        # Validate specific files
        for file_path in args.files:
            if not pathlib.Path(file_path).exists():
                print(f"File not found: {file_path}")
                continue
            validate_jsonl(
                file_path, expect_fail=args.expect_fail, force_version=args.version
            )
    else:
        # Run default tests
        print("Running default validation tests...\n")

        # Clean samples (should pass)
        if (pathlib.Path("data_samples/v1.0.0/clean")).exists():
            validate_jsonl(
                "data_samples/v1.0.0/clean/sensor_timeseries_ok.jsonl", False
            )
            validate_jsonl("data_samples/v1.0.0/clean/event_log_ok.jsonl", False)
            validate_jsonl("data_samples/v1.0.0/clean/maintenance_log_ok.jsonl", False)

        # Dirty samples (should fail)
        if (pathlib.Path("data_samples/v1.0.0/dirty")).exists():
            validate_jsonl(
                "data_samples/v1.0.0/dirty/sensor_timeseries_bad.jsonl", True
            )

        print("\n✅ All validation tests completed successfully!")
