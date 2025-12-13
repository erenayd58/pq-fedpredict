import argparse
import json
import sys
from pathlib import Path

from app import validator
from app.utils import load_schema, write_rejects


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file into a list of dicts, raising on malformed lines."""
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Failed to parse JSON in {path} at line {lineno}: {exc}"
                ) from exc
    return records


def validate_batch_file(path: Path, schema: str) -> int:
    """Validate one JSONL batch file and return the invalid record count."""
    print(f"Validating batch file: {path}")
    records = load_jsonl(path)
    if not records:
        print("File is empty, skipping.")
        return 0

    schema_dict = load_schema(schema)
    valids, invalids = validator.split_valid_invalid(records, schema_dict)

    valid_count = len(valids)
    invalid_count = len(invalids)
    rejects_file = (
        write_rejects(invalids, default_filename=path.name) if invalids else None
    )

    print(f"Valid records: {valid_count}")
    print(f"Invalid records: {invalid_count}")
    if invalid_count and rejects_file:
        print(f"Rejects written to: {rejects_file}")

    return invalid_count


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate JSONL batch files against a schema."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="JSONL files or directories to validate",
    )
    parser.add_argument(
        "--schema",
        default="v1.0.0/sensor_timeseries.schema.json",
        help="Schema name to use for validation",
    )

    args = parser.parse_args(argv)

    files: list[Path] = []
    for raw_path in args.paths:
        path = Path(raw_path)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.jsonl")))
        elif path.is_file():
            files.append(path)
        else:
            print(
                f"Warning: {path} is not a file or directory. Skipping.",
                file=sys.stderr,
            )

    if not files:
        print("No JSONL files found. Exiting.")
        return 1

    total_invalid = 0
    had_error = False

    for file_path in files:
        try:
            total_invalid += validate_batch_file(file_path, args.schema)
        except Exception as exc:  # noqa: BLE001
            had_error = True
            print(f"Error processing {file_path}: {exc}", file=sys.stderr)

    if had_error:
        print("Encountered errors during validation. Exit code = 1")
        return 1

    if total_invalid > 0:
        print(f"Total {total_invalid} invalid records found. Exit code = 1")
        return 1

    print("All batch files validated successfully. Exit code = 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
