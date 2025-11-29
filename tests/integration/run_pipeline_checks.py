from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Dict, Iterator, List

import numpy as np

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.data.generators.failure_models import label_at_time, make_timeline
from src.pipeline import split as split_mod
from src.pipeline.dataset_builder import BuilderConfig, DatasetBuilder
from src.pipeline.scaling import WindowScaler
from src.pipeline.windowing import load_cfg
from src.scripts.gen_synth import (
    SynthArgs,
    _client_seed,
    build_fault_spans,
    build_streams,
    load_project_cfg,
)


@dataclass
class TestResult:
    name: str
    passed: bool
    detail: str


def timeline_label_check(dataset_root: Path, args: SynthArgs) -> TestResult:
    client_id = "client_01"
    raw_dir = dataset_root / client_id / "raw"
    index_path = raw_dir / "index.jsonl"
    if not index_path.exists():
        return TestResult("Timeline labels", False, "index.jsonl not found")

    entries: List[Dict[str, object]] = []
    with index_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    if not entries:
        return TestResult("Timeline labels", False, "no window entries written")

    total_seconds = args.hours * 3600.0 / max(args.clients, 1)
    project_cfg = load_project_cfg(args.cfg)
    fault_spans = build_fault_spans(project_cfg)
    timeline = make_timeline(
        t=np.array([0.0], dtype=np.float64),
        fault_spans=fault_spans,
        seed=_client_seed(args.seed, 1),
        duration=total_seconds,
    )
    base_ms = 1_700_000_000_000 + _client_seed(args.seed, 1)

    mismatches = 0
    mismatch_examples: List[str] = []
    for entry in entries:
        meta_path = raw_dir / entry["meta_relpath"]
        with meta_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        start = float(meta["window_start_ts"])
        end = float(meta["window_end_ts"])
        mid_sec = ((start + end) / 2.0 - base_ms) / 1000.0
        expected = label_at_time(mid_sec, timeline)
        actual = meta.get("label")
        if expected != actual:
            mismatches += 1
            if len(mismatch_examples) < 5:
                mismatch_examples.append(
                    f"mid={mid_sec:.4f}s expected={expected} actual={actual}"
                )
    detail = f"checked {len(entries)} windows; mismatches={mismatches}"
    if mismatch_examples:
        detail += "; " + " | ".join(mismatch_examples)
    return TestResult("Timeline labels", mismatches == 0, detail)


def timestamp_monotonic_check(
    stream_factory: Callable[[], Iterator[Dict[str, object]]], fs_hz: float
) -> TestResult:
    prev_ts = None
    drift_max = 0.0
    step_expected = 1000.0 / fs_hz
    for _, record in zip(range(5000), stream_factory()):
        ts_raw = record.get("ts") or record.get("timestamp")
        if isinstance(ts_raw, str) and ts_raw.endswith("Z"):
            ts_raw = ts_raw.replace("Z", "+00:00")
        ts = float(datetime.fromisoformat(ts_raw).timestamp() * 1000.0)
        if prev_ts is not None:
            if ts <= prev_ts:
                return TestResult(
                    "Timestamp monotonic",
                    False,
                    f"timestamp {ts} <= previous {prev_ts}",
                )
            drift = abs((ts - prev_ts) - step_expected)
            drift_max = max(drift_max, drift)
        prev_ts = ts
    detail = f"max drift={drift_max:.6f} ms"
    return TestResult("Timestamp monotonic", drift_max <= 0.001, detail)


def channel_consistency_check(dataset_root: Path, cfg) -> TestResult:
    client_id = "client_01"
    raw_dir = dataset_root / client_id / "raw"
    index_path = raw_dir / "index.jsonl"
    with index_path.open("r", encoding="utf-8") as handle:
        entry = json.loads(handle.readline())
    meta_path = raw_dir / entry["meta_relpath"]
    data_path = raw_dir / entry["data_relpath"]
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    values = next(
        build_streams(
            cfg,
            SynthArgs(
                cfg="config/config.yaml",
                out=None,
                hours=0.0001,
                clients=1,
                seed=999,
                rpm=3000.0,
                load=0.8,
                teeth=6,
                label_source="scheduler",
            ),
        )["client_01"]()
    )
    order_ok = list(values["values"].keys()) == list(cfg.channels)
    with np.load(data_path) as npz:
        data = npz["data"]
    shape_ok = data.shape[0] == len(meta["channels"]) == len(cfg.channels)
    detail = f"order_ok={order_ok}, shape_ok={shape_ok}"
    return TestResult("Channel order", order_ok and shape_ok, detail)


def deterministic_generation_check(cfg, args: SynthArgs) -> TestResult:
    streams_a = build_streams(cfg, args)
    streams_b = build_streams(cfg, args)
    gen_a = streams_a["client_01"]()
    gen_b = streams_b["client_01"]()
    for i in range(1000):
        ra = next(gen_a)
        rb = next(gen_b)
        if ra != rb:
            return TestResult(
                "Deterministic generation", False, f"diverged at record {i}"
            )
    return TestResult("Deterministic generation", True, "first 1000 records identical")


def quality_gate_check(reject_dataset: Path) -> TestResult:
    rejects_dir = reject_dataset / "client_01" / "rejects"
    if not rejects_dir.exists():
        return TestResult("Quality gate", False, "rejects directory missing")
    files = list(rejects_dir.glob("*.json"))
    if not files:
        return TestResult("Quality gate", False, "no rejected windows")
    reasons = set()
    for path in files:
        with path.open("r", encoding="utf-8") as handle:
            rec = json.load(handle)
        reasons.add(rec.get("reason"))
    has_resampled = any("window resampled" in reason for reason in reasons if reason)
    detail = f"reasons={sorted(reasons)}"
    return TestResult("Quality gate", has_resampled, detail)


def link_fallback_check() -> TestResult:
    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        data_rel = Path("windows/win.npz")
        meta_rel = Path("windows/win.json")
        src_data = raw_dir / data_rel
        src_meta = raw_dir / meta_rel
        src_data.parent.mkdir(parents=True, exist_ok=True)
        np.savez(src_data, data=np.zeros((1, 1), dtype=np.float32))
        src_meta.write_text(
            json.dumps({"label": "healthy", "fs_hz": 6400, "n_samples": 1}),
            encoding="utf-8",
        )
        entry = {"data_relpath": str(data_rel), "meta_relpath": str(meta_rel)}
        subset_root = tmp_path / "subset"
        subset_root.mkdir(parents=True, exist_ok=True)
        original_link = split_mod.os.link
        try:

            def fail_link(*args, **kwargs):
                raise OSError("forced failure")

            split_mod.os.link = fail_link
            split_mod._materialize(entry, raw_dir, subset_root, copy_mode="link")
        finally:
            split_mod.os.link = original_link
        copied = (subset_root / data_rel).exists() and (subset_root / meta_rel).exists()
        return TestResult(
            "Link fallback",
            copied,
            "copy2 fallback invoked" if copied else "missing copied files",
        )


def run_pipeline_checks() -> List[TestResult]:
    results: List[TestResult] = []
    cfg = load_cfg("config/config.yaml")
    args = SynthArgs(
        cfg="config/config.yaml",
        out=None,
        hours=0.002,
        clients=1,
        seed=123,
        rpm=2800.0,
        load=0.75,
        teeth=6,
        label_source="timeline",
    )
    window_hours = (cfg.window_size / cfg.fs_hz) / 3600.0
    target_hours = max(args.hours - window_hours, max(args.hours * 0.1, 1e-6))
    streams = build_streams(cfg, args)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        builder_config = BuilderConfig(
            target_hours=target_hours,
            clients=tuple(streams.keys()),
            label_source="timeline",
            reject_resampled=False,
            max_missing_pct=100.0,
            writer_compress=False,
            writer_format="npz",
            auto_fit_scaler=False,
        )
        builder = DatasetBuilder(window_cfg=cfg, scaler=None, config=builder_config)
        dataset_root = tmp_path / "dataset_timeline"
        builder.build(
            streams, out_root=str(dataset_root), extra_meta={"seed": args.seed}
        )

        results.append(timeline_label_check(dataset_root, args))

        streams_check = build_streams(cfg, args)
        results.append(timestamp_monotonic_check(streams_check["client_01"], cfg.fs_hz))

        results.append(channel_consistency_check(dataset_root, cfg))

        results.append(deterministic_generation_check(cfg, args))

        # Quality gate check with reject_resampled=True
        reject_config = BuilderConfig(
            target_hours=target_hours,
            clients=tuple(streams.keys()),
            label_source="timeline",
            reject_resampled=True,
            max_missing_pct=100.0,
            writer_compress=False,
            writer_format="npz",
            auto_fit_scaler=False,
        )
        reject_builder = DatasetBuilder(
            window_cfg=cfg, scaler=None, config=reject_config
        )
        reject_root = tmp_path / "dataset_rejects"
        reject_builder.build(
            build_streams(cfg, args),
            out_root=str(reject_root),
            extra_meta={"seed": args.seed},
        )
        results.append(quality_gate_check(reject_root))

    results.append(link_fallback_check())
    return results


def main() -> None:
    results = run_pipeline_checks()
    all_passed = True
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"{status} | {result.name} | {result.detail}")
        all_passed &= result.passed
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
