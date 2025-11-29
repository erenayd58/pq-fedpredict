from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

import numpy as np
import yaml

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.data.generators import (  # noqa: E402
    gen_acoustic,
    gen_current,
    gen_temperature,
    gen_vibration,
    make_single_fault_timeline,
    make_time,
    make_timeline,
    simulate_machine_state,
)
from src.data.generators.failure_models import FAULT_TO_SUBSYSTEM  # noqa: E402
from src.pipeline.windowing import load_cfg


def _resample_signal(
    signal: np.ndarray, src_t: np.ndarray, dst_t: np.ndarray, *, method: str
) -> np.ndarray:
    signal = signal.astype(np.float64, copy=False)
    if method == "linear":
        return np.interp(dst_t, src_t, signal).astype(np.float32, copy=False)
    if method == "zoh":
        idx = np.interp(dst_t, src_t, np.arange(src_t.size))
        idx = np.clip(np.floor(idx).astype(int), 0, src_t.size - 1)
        return signal[idx].astype(np.float32, copy=False)
    raise ValueError(f"Unsupported resample method '{method}'.")


def _sliding_rms(signal: np.ndarray, window: int) -> np.ndarray:
    window = max(int(window), 1)
    if window == 1:
        return np.abs(signal.astype(np.float64, copy=False))
    kernel = np.ones(window, dtype=np.float64) / window
    power = signal.astype(np.float64, copy=False) ** 2
    smoothed = np.convolve(power, kernel, mode="same")
    return np.sqrt(np.maximum(smoothed, 1e-12))


@dataclass(frozen=True)
class SynthArgs:
    cfg: str
    out: Optional[str]
    hours: float
    clients: int
    seed: int
    rpm: float
    load: float
    teeth: int
    label_source: str


def load_project_cfg(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_fault_spans(project_cfg: Mapping[str, object]) -> Dict[str, float]:
    default = {
        "F1": 0.10,
        "F2": 0.08,
        "F3": 0.06,
        "F4": 0.06,
        "F5": 0.05,
        "F6": 0.05,
    }
    mix = project_cfg.get("failure_mix")
    if not isinstance(mix, Mapping):
        return default
    spans: Dict[str, float] = {}
    for label, stages in mix.items():
        if not isinstance(stages, Mapping):
            continue
        total = 0.0
        for value in stages.values():
            try:
                total += float(value)
            except (TypeError, ValueError):
                continue
        if total > 0.0:
            spans[label] = total
    return spans or default


def build_channel_fs_map(
    project_cfg: Mapping[str, object], window_cfg
) -> Dict[str, float]:
    sampling = project_cfg.get("sampling") or {}
    fs_map: Dict[str, float] = {}
    for channel in window_cfg.channels:
        prefix = str(channel).split("_", 1)[0].lower()
        key = f"{prefix}_hz"
        raw = sampling.get(key) if isinstance(sampling, Mapping) else None
        try:
            fs_map[channel] = float(raw)
        except (TypeError, ValueError):
            fs_map[channel] = float(window_cfg.fs_hz)
    return fs_map


def _to_iso(ts_ms: float) -> str:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    # Use microseconds precision for high-frequency sampling (e.g., 6400 Hz)
    return dt.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _client_seed(base_seed: int, client_index: int) -> int:
    return base_seed + client_index * 10_000


def make_stream_for_client(
    client_index: int,
    cfg,
    *,
    hours: float,
    clients: int,
    rpm: float,
    load: float,
    teeth: int,
    seed: int,
    label_source: str,
    fault_spans: Optional[Dict[str, float]],
    channel_fs: Mapping[str, float],
    resample_methods: Mapping[str, str],
) -> Callable[[], Iterator[Dict[str, object]]]:
    fault_spans = fault_spans or {}
    label_source_lower = label_source.lower()

    def stream() -> Iterator[Dict[str, object]]:
        fs_out = float(cfg.fs_hz)
        total_seconds = max(hours * 3600.0 / max(clients, 1), 0.0)
        t_out = make_time(fs_out, total_seconds)
        if t_out.size == 0:
            return

        base_seed = _client_seed(seed, client_index)
        timeline_sec: List[Tuple[float, float, str]] = []
        if label_source_lower.startswith("single_fault:"):
            fault_label = label_source.split(":", 1)[1].strip().upper()
            timeline_sec = make_single_fault_timeline(total_seconds, fault_label)
        elif label_source_lower in {"timeline", "scheduler"}:
            timeline_sec = make_timeline(
                t=np.array([0.0], dtype=np.float64),
                fault_spans=fault_spans,
                seed=base_seed,
                duration=total_seconds,
                min_block_seconds=max(3.0, 0.1 * total_seconds),
            )
        else:
            raise ValueError(f"Unsupported label source '{label_source}'.")

        state_out = simulate_machine_state(
            t_out,
            base_load=load,
            base_rpm=rpm,
            fault_timeline=timeline_sec,
            seed=base_seed + 100,
        )

        channel_native_signals: Dict[str, np.ndarray] = {}
        channel_native_time: Dict[str, np.ndarray] = {}

        accel_fs = channel_fs.get("accel_x", fs_out)
        t_accel = make_time(accel_fs, total_seconds)
        state_accel = state_out.resample(t_accel)
        channel_native_time["accel_x"] = t_accel
        channel_native_time["accel_y"] = t_accel
        channel_native_time["accel_z"] = t_accel
        channel_native_signals["accel_x"] = gen_vibration(
            state_accel, axis_gain=1.0, seed=base_seed + 1
        )
        channel_native_signals["accel_y"] = gen_vibration(
            state_accel, axis_gain=0.92, seed=base_seed + 2
        )
        channel_native_signals["accel_z"] = gen_vibration(
            state_accel, axis_gain=0.85, seed=base_seed + 3
        )

        current_fs = channel_fs.get("current", fs_out)
        t_current = make_time(current_fs, total_seconds)
        state_current = state_out.resample(t_current)
        current_native = gen_current(state_current, seed=base_seed + 4)
        channel_native_signals["current"] = current_native
        channel_native_time["current"] = t_current

        acoustic_fs = channel_fs.get("acoustic", fs_out)
        t_acoustic = make_time(acoustic_fs, total_seconds)
        state_acoustic = state_out.resample(t_acoustic)
        acoustic_native = gen_acoustic(state_acoustic, teeth=teeth, seed=base_seed + 5)
        channel_native_signals["acoustic"] = acoustic_native
        channel_native_time["acoustic"] = t_acoustic

        temp_fs = channel_fs.get("temp", fs_out)
        t_temp = make_time(temp_fs, total_seconds)
        state_temp = state_out.resample(t_temp)
        cycles = max(int(round(current_fs / 50.0)), 1)
        window = max(int(cycles * 5), 8)
        current_rms_native = _sliding_rms(current_native, window)
        current_rms_temp = np.interp(t_temp, t_current, current_rms_native)
        temp_native = gen_temperature(
            state_temp, current_rms=current_rms_temp, seed=base_seed + 6
        )
        channel_native_signals["temp"] = temp_native
        channel_native_time["temp"] = t_temp

        channel_lookup: Dict[str, np.ndarray] = {}
        for channel, native_signal in channel_native_signals.items():
            t_native = channel_native_time[channel]
            prefix = channel.split("_", 1)[0]
            method = (
                resample_methods.get(channel)
                or resample_methods.get(prefix)
                or resample_methods.get("default")
                or "linear"
            )
            method = str(method)
            channel_lookup[channel] = _resample_signal(
                native_signal, t_native, t_out, method=method
            )

        channel_fs_map = {
            channel: channel_fs.get(channel, fs_out) for channel in channel_lookup
        }
        failure_labels = state_out.failure_mode_names()
        operating_labels = state_out.operating_mode_names()
        loads = state_out.load.astype(np.float64, copy=False)
        rpms = state_out.rpm.astype(np.float64, copy=False)
        tsf = state_out.time_since_failure_start.astype(np.float64, copy=False)

        timeline_ms_entries: Optional[List[Dict[str, object]]] = None
        if timeline_sec:
            base_ms = 1_700_000_000_000 + _client_seed(seed, client_index)
            timeline_ms_entries = [
                {
                    "start_ms": base_ms + start * 1000.0,
                    "end_ms": base_ms + end * 1000.0,
                    "label": str(label),
                }
                for start, end, label in timeline_sec
            ]

        client_id = f"client_{client_index:02d}"
        site_id = f"SITE_{client_index:02d}"
        machine_id = f"M_{client_index:02d}"
        base_timestamp_ms = 1_700_000_000_000 + _client_seed(seed, client_index)
        base_timestamp_us = int(round(base_timestamp_ms * 1000.0))
        # Calculate step in microseconds: for 6400Hz -> 156.25 us per sample
        dt_us = 1_000_000.0 / fs_out
        base_step_us = int(np.floor(dt_us))
        step_remainder = dt_us - base_step_us
        error_us = 0.0
        current_us = base_timestamp_us

        for idx in range(t_out.size):
            ts_ms = current_us / 1000.0
            ts_iso = _to_iso(ts_ms)
            values = {ch: float(channel_lookup[ch][idx]) for ch in cfg.channels}

            # Determine subsystem from fault label
            fault_label = str(failure_labels[idx])
            subsystem_label = FAULT_TO_SUBSYSTEM.get(fault_label, "SPINDLE")

            # Map subsystem to lowercase for schema compliance
            subsystem_map = {
                "SPINDLE": "spindle",
                "TOOL": "spindle",  # Tool faults affect spindle subsystem
                "AXIS": "axisX",  # Default to X-axis (can be varied)
                "COOLANT": "coolant",
                "HYDRAULIC": "hydraulic",
                "POWER": "spindle",  # Power affects spindle
            }
            subsystem = subsystem_map.get(subsystem_label, "spindle")

            # Determine axis_id based on fault
            axis_id = "spindle"
            if fault_label in ["F11"]:
                axis_id = "X"
            elif fault_label in ["F12"]:
                axis_id = "Y"
            elif fault_label in ["F13"]:
                axis_id = "Z"

            record = {
                "schema_ver": "dc/v1.1.0",  # ✅ UPDATED to v1.1.0
                "record_type": "sensor_timeseries",
                "seq": idx,
                "ts": ts_iso,
                "site_id": site_id,
                "machine_id_mask": machine_id,
                "subsystem": subsystem,
                "client_id": client_id,
                "fs_hz": fs_out,
                "qos_flag": 0,
                "values": values,
                # ✅ NEW v1.1.0 FIELDS
                "operating_mode": str(operating_labels[idx]),
                "spindle_rpm": float(rpms[idx]),
                "axis_id": axis_id,
                "meta": {
                    "load": float(loads[idx]),
                    "rpm": float(rpms[idx]),
                    "time_since_failure": float(tsf[idx]),
                    "operating_mode": str(operating_labels[idx]),
                    "label_hint": str(failure_labels[idx]),
                    # ✅ NEW: Hierarchical labeling (v1.1.0)
                    "subsystem_label": subsystem_label,
                    "fault_label": (
                        fault_label.upper() if fault_label != "healthy" else "HEALTHY"
                    ),
                },
            }
            if idx == 0:
                record["channel_fs"] = channel_fs_map
                if timeline_ms_entries is not None:
                    record["timeline"] = timeline_ms_entries
                    record["timeline_seconds"] = timeline_sec
            yield record

            increment_us = base_step_us
            error_us += step_remainder
            if error_us >= 1.0:
                extra = int(error_us)
                increment_us += extra
                error_us -= extra
            current_us += increment_us

    stream.__doc__ = f"Record stream for client_{client_index:02d}"
    return stream


def build_streams(
    cfg,
    args: SynthArgs,
    fault_spans: Optional[Dict[str, float]] = None,
    channel_fs: Optional[Mapping[str, float]] = None,
    resample_methods: Optional[Mapping[str, str]] = None,
) -> Dict[str, Callable[[], Iterator[Dict[str, object]]]]:
    project_cfg: Optional[Mapping[str, object]] = None
    if fault_spans is None or channel_fs is None:
        project_cfg = load_project_cfg(args.cfg)
    if fault_spans is None:
        fault_spans = build_fault_spans(project_cfg or {})
    if channel_fs is None:
        channel_fs = build_channel_fs_map(project_cfg or {}, cfg)
    if resample_methods is None:
        resample_methods = {str(k): str(v) for k, v in cfg.resample_strategy.items()}

    streams: Dict[str, Callable[[], Iterator[Dict[str, object]]]] = {}
    for idx in range(1, args.clients + 1):
        client_id = f"client_{idx:02d}"
        streams[client_id] = make_stream_for_client(
            idx,
            cfg,
            hours=args.hours,
            clients=args.clients,
            rpm=args.rpm,
            load=args.load,
            teeth=args.teeth,
            seed=args.seed,
            label_source=args.label_source,
            fault_spans=fault_spans,
            channel_fs=channel_fs,
            resample_methods=resample_methods,
        )
    return streams


def _write_client_stream(
    client_id: str,
    factory: Callable[[], Iterator[Dict[str, object]]],
    out_dir: Path,
    cfg,
    args: SynthArgs,
    fault_spans: Dict[str, float],
) -> Dict[str, object]:
    base_dir = out_dir / client_id
    base_dir.mkdir(parents=True, exist_ok=True)
    stream_path = base_dir / "stream.jsonl"
    timeline_path = base_dir / "timeline.json"
    run_metadata_path = base_dir / "run_metadata.json"

    fs = float(cfg.fs_hz)
    total_seconds = max(args.hours * 3600.0 / max(args.clients, 1), 0.0)

    count = 0
    timeline_seconds: Optional[List[Tuple[float, float, str]]] = None
    with stream_path.open("w", encoding="utf-8") as handle:
        for record in factory():
            if timeline_seconds is None:
                if "timeline_seconds" in record:
                    timeline_seconds = record["timeline_seconds"]
                elif "timeline" in record:
                    timeline_data = record["timeline"]
                    if isinstance(timeline_data, list):
                        timeline_seconds = [
                            (
                                (
                                    float(seg.get("start_ms", 0.0)) / 1000.0,
                                    float(seg.get("end_ms", 0.0)) / 1000.0,
                                    str(seg.get("label", "healthy")),
                                )
                                if isinstance(seg, dict)
                                else tuple(seg)
                            )  # type: ignore[arg-type]
                            for seg in timeline_data
                        ]
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")
            count += 1

    if timeline_seconds:
        with timeline_path.open("w", encoding="utf-8") as handle:
            json.dump(timeline_seconds, handle, ensure_ascii=False, indent=2)
        timeline_ref = timeline_path.as_posix()
    else:
        timeline_ref = None

    # Generate run_metadata.json for RUL pipeline
    if timeline_seconds:
        # Extract failure events from timeline
        failure_events = []
        healthy_labels = {"healthy", "HEALTHY", "normal", "NORMAL", "ok", "OK"}

        for interval in timeline_seconds:
            start_s, end_s, label = interval[0], interval[1], str(interval[2])
            if label not in healthy_labels:
                # Convert seconds to ISO timestamp
                base_ts = datetime.fromtimestamp(1_700_000_000, tz=timezone.utc)
                ts_start = (
                    (base_ts + _dt.timedelta(seconds=start_s))
                    .isoformat()
                    .replace("+00:00", "Z")
                )
                ts_end = (
                    (base_ts + _dt.timedelta(seconds=end_s))
                    .isoformat()
                    .replace("+00:00", "Z")
                )

                # Determine subsystem
                subsystem = FAULT_TO_SUBSYSTEM.get(label.upper(), "UNKNOWN")

                failure_events.append(
                    {
                        "ts_start": ts_start,
                        "ts_end": ts_end,
                        "fault_label": label.upper(),
                        "subsystem": subsystem,
                    }
                )

        # Create run metadata
        base_ts = datetime.fromtimestamp(1_700_000_000, tz=timezone.utc)
        run_metadata = {
            "run_id": f"{client_id}_run_001",
            "component": "spindle",  # Default, can be made configurable
            "run_start_ts": base_ts.isoformat().replace("+00:00", "Z"),
            "run_end_ts": (base_ts + _dt.timedelta(seconds=total_seconds))
            .isoformat()
            .replace("+00:00", "Z"),
            "duration_seconds": total_seconds,
            "fs_hz": fs,
            "timeline_seconds": timeline_seconds,
            "failure_events": failure_events,
            "label_source": args.label_source,
            "censored": len(failure_events) == 0,  # No failures = censored run
        }

        with run_metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(run_metadata, handle, ensure_ascii=False, indent=2)
        run_metadata_ref = run_metadata_path.as_posix()
    else:
        run_metadata_ref = None

    return {
        "records": count,
        "stream_path": stream_path.as_posix(),
        "timeline_path": timeline_ref,
        "run_metadata_path": run_metadata_ref,
        "fs_hz": fs,
        "duration_seconds": total_seconds,
    }


def write_streams(
    streams: Mapping[str, Callable[[], Iterator[Dict[str, object]]]],
    out_dir: Path,
    cfg,
    args: SynthArgs,
    fault_spans: Dict[str, float],
    channel_fs: Mapping[str, float],
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "clients": {},
        "meta": {
            "seed": args.seed,
            "rpm": args.rpm,
            "load": args.load,
            "channel_native_fs": dict(channel_fs) if channel_fs is not None else {},
            "label_source": args.label_source,
        },
    }
    for client_id, factory in streams.items():
        summary["clients"][client_id] = _write_client_stream(
            client_id,
            factory,
            out_dir,
            cfg,
            args,
            fault_spans,
        )
    with (out_dir / "synth_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def parse_args() -> SynthArgs:
    parser = argparse.ArgumentParser(
        description="Generate synthetic sensor streams for PQ-FedPredict."
    )
    parser.add_argument(
        "--cfg",
        default="config/config.yaml",
        help="YAML config path (project + windowing parameters).",
    )
    parser.add_argument(
        "--out", help="Output directory for raw record streams (JSONL per client)."
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=50.0,
        help="Total duration in hours (distributed across clients).",
    )
    parser.add_argument(
        "--clients", type=int, default=5, help="Number of simulated clients."
    )
    parser.add_argument(
        "--client",
        type=int,
        help="Alias for --clients when emitting a single scenario.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Global seed for deterministic generation."
    )
    parser.add_argument(
        "--rpm", type=float, default=3000.0, help="Nominal spindle speed (RPM)."
    )
    parser.add_argument(
        "--load", type=float, default=0.8, help="Normalised load (0-1)."
    )
    parser.add_argument(
        "--teeth", type=int, default=6, help="Tool teeth count for acoustic harmonics."
    )
    parser.add_argument(
        "--label-source",
        default="scheduler",
        help=(
            "Label strategy. Use 'scheduler' (default), 'timeline', or 'single_fault:<Fx>' "
            "to lock the sequence to a single failure mode."
        ),
    )
    parsed = parser.parse_args()
    if parsed.client is not None:
        parsed.clients = parsed.client
    return SynthArgs(
        cfg=parsed.cfg,
        out=parsed.out,
        hours=parsed.hours,
        clients=parsed.clients,
        seed=parsed.seed,
        rpm=parsed.rpm,
        load=parsed.load,
        teeth=parsed.teeth,
        label_source=parsed.label_source,
    )


def main() -> None:
    args = parse_args()
    project_cfg = load_project_cfg(args.cfg)
    cfg = load_cfg(args.cfg)
    fault_spans = build_fault_spans(project_cfg)
    channel_fs = build_channel_fs_map(project_cfg, cfg)
    resample_methods = {str(k): str(v) for k, v in cfg.resample_strategy.items()}
    streams = build_streams(
        cfg,
        args,
        fault_spans=fault_spans,
        channel_fs=channel_fs,
        resample_methods=resample_methods,
    )

    if args.out:
        out_dir = Path(args.out)
        summary = write_streams(streams, out_dir, cfg, args, fault_spans, channel_fs)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print("Synthetic stream factories ready (no output directory provided).")


if __name__ == "__main__":
    main()
