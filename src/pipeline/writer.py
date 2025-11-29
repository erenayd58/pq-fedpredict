from __future__ import annotations

"""
Implements atomic window persistence for PQ-FedPredict Labor Bench.

Quick tests:
    python -c "import numpy as np; from src.pipeline.writer import write_window; meta={'channels':['accel_x','temp'],'n_samples':4,'window_id':'demo','site_id':'SITE','machine_id_mask':'M1','window_start_ts':1_700_000_000_000.0}; arr=np.arange(8,dtype=np.float64).reshape(2,4); write_window(arr, meta, 'experiments/demo', fmt='npy', compress=True)"
    python -c "import numpy as np; from src.pipeline.writer import write_batch; windows=[(np.zeros((2,4)),{'channels':['accel_x','temp'],'n_samples':4,'window_id':f'demo{i}','site_id':'SITE','machine_id_mask':'M1','window_start_ts':1_700_000_000_000.0}) for i in range(3)]; print(write_batch(windows, 'experiments/demo_batch'))"
"""

import gzip
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, Iterable, Iterator, Tuple

import numpy as np

Window = Tuple[np.ndarray, Dict[str, object]]

logger = logging.getLogger(__name__)


def _ensure_dir(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:  # pragma: no cover - defensive
        raise IOError(f"Failed to create directory {path}") from exc


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    _ensure_dir(target.parent)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        except OSError as exc:
            tmp_path.unlink(missing_ok=True)
            raise IOError(f"Failed to write temp file for {target}") from exc
    try:
        os.replace(tmp_path, target)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        raise IOError(f"Failed to replace {target} atomically") from exc


def _json_dumps(obj: Dict[str, object]) -> bytes:
    try:
        text = json.dumps(
            obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unable to serialise metadata: {exc}") from exc
    return text.encode("utf-8")


def _date_parts(ts_ms: float) -> Tuple[str, str, str]:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    return f"{dt.year:04d}", f"{dt.month:02d}", f"{dt.day:02d}"


def _cast_by_channel(data: np.ndarray, channels: Iterable[str]) -> np.ndarray:
    arr = np.asarray(data)
    if arr.dtype == np.float32:
        return arr
    sensor_mask = np.array(
        [ch.lower().startswith(("accel", "acoustic")) for ch in channels],
        dtype=bool,
    )
    if not sensor_mask.any():
        return arr
    # high-rate sensors (accel/acoustic) → float32, others unchanged (numpy arrays enforce a single dtype, so casting affects all channels in mixed windows)
    return arr.astype(np.float32, copy=False)


def write_window(
    data: np.ndarray,
    meta: Dict[str, object],
    out_dir: str,
    fmt: str = "npz",
    compress: bool = True,
) -> None:
    if not isinstance(data, np.ndarray):
        raise TypeError("data must be a numpy.ndarray")
    required_meta = {
        "channels",
        "n_samples",
        "window_id",
        "site_id",
        "machine_id_mask",
        "window_start_ts",
    }
    missing = sorted(required_meta - meta.keys())
    if missing:
        raise ValueError(f"Metadata missing keys: {missing}")
    channels = meta["channels"]
    if not isinstance(channels, (list, tuple)):
        raise TypeError("meta['channels'] must be a list or tuple")
    expected = (len(channels), int(meta["n_samples"]))
    if data.shape != expected:
        raise ValueError(f"Expected (C,T)={expected} got {data.shape}")
    data = _cast_by_channel(data, channels)

    win_id = str(meta["window_id"])
    site_id = str(meta["site_id"])
    machine_id = str(meta["machine_id_mask"])
    year, month, day = _date_parts(float(meta["window_start_ts"]))

    base_out = Path(out_dir)
    _ensure_dir(base_out)
    base_dir = base_out / "windows" / site_id / machine_id / year / month / day
    _ensure_dir(base_dir)

    if fmt not in {"npz", "npy"}:
        raise ValueError("fmt must be either 'npz' or 'npy'")

    if fmt == "npz":
        array_path = base_dir / f"win_{win_id}.npz"
        array_bytes = _save_npz_bytes(data, compress=compress)
    else:
        suffix = ".npy.gz" if compress else ".npy"
        array_path = base_dir / f"win_{win_id}{suffix}"
        array_bytes = _save_npy_bytes(data, compress=compress)

    meta_path = base_dir / f"win_{win_id}.json"
    _atomic_write_bytes(array_path, array_bytes)
    _atomic_write_bytes(meta_path, _json_dumps(meta))

    data_rel = array_path.relative_to(base_out).as_posix()
    meta_rel = meta_path.relative_to(base_out).as_posix()
    index_record = dict(meta)
    index_record.update(
        {
            "data_relpath": data_rel,
            "meta_relpath": meta_rel,
        }
    )
    for key in ("window_end_ts", "fs_hz", "quality"):
        if key in meta:
            index_record[key] = meta[key]

    index_path = base_out / "index.jsonl"
    with open(index_path, "a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                index_record, ensure_ascii=False, separators=(",", ":"), sort_keys=True
            )
        )
        handle.write("\n")


def write_batch(
    windows_iter: Iterable[Window],
    out_dir: str,
    shard_size: int = 1024,
    continue_on_error: bool = False,
    **kw,
) -> Dict[str, int]:
    written = failed = shards = 0
    iterator: Iterator[Window] = iter(windows_iter)
    while True:
        shard = []
        try:
            for _ in range(shard_size):
                shard.append(next(iterator))
        except StopIteration:
            pass
        if shard:
            shards += 1
        for data, meta in shard:
            win_id = meta.get("window_id", "<unknown>")
            try:
                write_window(data, meta, out_dir, **kw)
                written += 1
            except Exception as exc:  # pragma: no cover - defensive
                failed += 1
                msg = f"Failed to write window {win_id}: {exc}"
                if continue_on_error:
                    if logger.hasHandlers():
                        logger.error(msg)
                    else:  # pragma: no cover - defensive
                        print(msg)
                    continue
                raise
        if len(shard) < shard_size:
            break
    return {
        "written": written,
        "failed": failed,
        "shards": shards,
        "shard_size": shard_size,
    }


def _save_npz_bytes(array: np.ndarray, compress: bool) -> bytes:
    import io

    buffer = io.BytesIO()
    if compress:
        np.savez_compressed(buffer, data=array)
    else:
        np.savez(buffer, data=array)
    return buffer.getvalue()


def _save_npy_bytes(array: np.ndarray, compress: bool) -> bytes:
    import io

    buffer = io.BytesIO()
    np.save(buffer, array)
    raw = buffer.getvalue()
    if compress:
        return gzip.compress(raw)
    return raw
