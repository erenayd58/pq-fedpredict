from __future__ import annotations

"""
Dataset builder that stitches together windowing, scaling, and persistence for PQ-FedPredict Labor Bench.

Usage
-----
    from src.pipeline.dataset_builder import DatasetBuilder
    from src.pipeline.windowing import load_cfg, to_windows
    from src.pipeline.scaling import WindowScaler

    window_cfg = load_cfg("config/lab_config.yaml")
    scaler = WindowScaler()
    builder = DatasetBuilder(window_cfg=window_cfg, scaler=scaler)
    summary = builder.build(streams_by_client, out_root="dataset")

Quick smoke (requires synthetic stream):
    python -c "import numpy as np, time; from src.pipeline.windowing import load_cfg, to_windows; from src.pipeline.dataset_builder import DatasetBuilder; \
cfg=load_cfg('config/lab_config.yaml'); \
def dummy_stream(): \
    base=int(time.time()*1000); \
    for i in range(5000): \
        yield {'timestamp':base+i*int(1000*cfg.stride/cfg.fs_hz),'site_id':'SITE','machine_id_mask':'M1','values':{c:float(i) for c in cfg.channels}}; \
streams={'client_01': dummy_stream()}; \
builder=DatasetBuilder(window_cfg=cfg); \
print(builder.build(streams, out_root='dataset/demo'))"
"""

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from src.pipeline.scaling import WindowScaler
from src.pipeline.windowing import (
    WindowingConfig,
)
from src.pipeline.windowing import load_cfg as load_window_config
from src.pipeline.windowing import (
    to_windows,
)
from src.pipeline.writer import write_window

logger = logging.getLogger(__name__)

DEFAULT_CLIENT_IDS = tuple(f"client_{i:02d}" for i in range(1, 6))
DEFAULT_LABEL_RATIOS = {
    "healthy": 0.60,
    "F1": 0.10,
    "F2": 0.08,
    "F3": 0.06,
    "F4": 0.06,
    "F5": 0.05,
    "F6": 0.05,
}


def _build_default_client_weights(
    clients: Sequence[str], labels: Sequence[str]
) -> Dict[str, Dict[str, float]]:
    weights: Dict[str, Dict[str, float]] = {}
    n_clients = len(clients)
    for label_idx, label in enumerate(labels):
        distribution: Dict[str, float] = {}
        total = 0.0
        for client_idx, client in enumerate(clients):
            weight = 1.0 + ((label_idx + client_idx) % n_clients)
            distribution[client] = weight
            total += weight
        for client in clients:
            distribution[client] = distribution[client] / total
        weights[label] = distribution
    return weights


def _distribute_integer(total: int, weights: Dict[str, float]) -> Dict[str, int]:
    if total <= 0:
        return {k: 0 for k in weights}
    acc: Dict[str, int] = {}
    remainders: List[Tuple[str, float]] = []
    total_weight = sum(weights.values())
    if total_weight <= 0:
        uniform = total / len(weights)
        base = int(math.floor(uniform))
        remainder_count = total - base * len(weights)
        for idx, key in enumerate(weights):
            acc[key] = base + (1 if idx < remainder_count else 0)
        return acc
    running = 0
    for key, weight in weights.items():
        fraction = (weight / total_weight) * total
        base = int(math.floor(fraction))
        acc[key] = base
        running += base
        remainders.append((key, fraction - base))
    remaining = total - running
    remainders.sort(key=lambda item: item[1], reverse=True)
    idx = 0
    while remaining > 0 and idx < len(remainders):
        acc[remainders[idx][0]] += 1
        remaining -= 1
        idx += 1
    if remaining > 0:
        keys = list(weights.keys())
        for i in range(remaining):
            acc[keys[i % len(keys)]] += 1
    return acc


@dataclass
class BuilderConfig:
    target_hours: float = 50.0
    label_ratios: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_LABEL_RATIOS)
    )
    clients: Sequence[str] = field(default_factory=lambda: DEFAULT_CLIENT_IDS)
    client_label_weights: Optional[Dict[str, Dict[str, float]]] = None
    label_source: str = "scheduler"  # scheduler | timeline
    reject_resampled: bool = False
    out_root: str = "dataset"
    rejects_dir: str = "rejects"
    writer_format: str = "npz"
    writer_compress: bool = True
    segment_windows: int = 128
    fs_tolerance_pct: float = 0.01
    max_missing_pct: float = 5.0
    max_jitter_ms: float = 50.0
    auto_fit_scaler: bool = True


class ClientLabelScheduler:
    """Generates label sequence per client respecting window quotas."""

    def __init__(self, quotas: Dict[str, int], segment: int = 128):
        self.remaining = {
            label: int(count) for label, count in quotas.items() if count > 0
        }
        self.segment = max(segment, 1)
        self._buffer: List[str] = []

    def next_label(self) -> Optional[str]:
        while not self._buffer:
            label = self._select_label()
            if label is None:
                return None
            batch = min(self.segment, self.remaining[label])
            self._buffer.extend([label] * batch)
            self.remaining[label] -= batch
            if self.remaining[label] == 0:
                del self.remaining[label]
        return self._buffer.pop(0)

    def consume_label(self, label: str) -> bool:
        if label in self._buffer:
            self._buffer.remove(label)
            return True
        if label not in self.remaining:
            return False
        self.remaining[label] -= 1
        if self.remaining[label] <= 0:
            del self.remaining[label]
        return True

    def _select_label(self) -> Optional[str]:
        if not self.remaining:
            return None
        return max(self.remaining.items(), key=lambda item: (item[1], item[0]))[0]

    def total_remaining(self) -> int:
        return sum(self.remaining.values())


class DatasetBuilder:
    """High-level orchestration for building federated datasets from streaming windows."""

    def __init__(
        self,
        window_cfg: Optional[WindowingConfig] = None,
        scaler: Optional[WindowScaler] = None,
        config: Optional[BuilderConfig] = None,
    ) -> None:
        self.window_cfg = window_cfg or load_window_config()
        self.scaler = scaler or WindowScaler()
        self.config = config or BuilderConfig()
        if self.config.label_source not in {"scheduler", "timeline"}:
            raise ValueError(f"Unsupported label_source '{self.config.label_source}'")
        labels = list(self.config.label_ratios.keys())
        if self.config.client_label_weights is None:
            self.config.client_label_weights = _build_default_client_weights(
                self.config.clients, labels
            )
        total_ratio = sum(self.config.label_ratios.values())
        if not math.isclose(total_ratio, 1.0, rel_tol=1e-3):
            raise ValueError("Label ratios must sum to 1.0")
        self.window_stride_seconds = self.window_cfg.stride / self.window_cfg.fs_hz
        self.window_duration_seconds = (
            self.window_cfg.window_size / self.window_cfg.fs_hz
        )
        self.target_windows = self._compute_target_windows()
        self.client_label_targets = self._distribute_targets_per_client()
        self.schedulers = {
            client: ClientLabelScheduler(quotas, segment=self.config.segment_windows)
            for client, quotas in self.client_label_targets.items()
        }
        self.reports: Dict[str, Dict[str, Any]] = {}
        self._client_timelines: Dict[str, List[Tuple[float, float, str]]] = {}

    def _compute_target_windows(self) -> Dict[str, int]:
        total_windows = int(
            round((self.config.target_hours * 3600) / self.window_stride_seconds)
        )
        targets: Dict[str, int] = {}
        cumulative = 0
        remainders: List[Tuple[str, float]] = []
        for label, ratio in self.config.label_ratios.items():
            raw = ratio * total_windows
            base = int(math.floor(raw))
            targets[label] = base
            cumulative += base
            remainders.append((label, raw - base))
        remaining = total_windows - cumulative
        remainders.sort(key=lambda item: item[1], reverse=True)
        idx = 0
        while remaining > 0 and idx < len(remainders):
            targets[remainders[idx][0]] += 1
            remaining -= 1
            idx += 1
        if remaining > 0:
            labels = list(self.config.label_ratios.keys())
            for i in range(remaining):
                targets[labels[i % len(labels)]] += 1
        return targets

    def _distribute_targets_per_client(self) -> Dict[str, Dict[str, int]]:
        result: Dict[str, Dict[str, int]] = {
            client: {} for client in self.config.clients
        }
        for label, total in self.target_windows.items():
            weights = self.config.client_label_weights.get(label, {})
            normalized_weights = {
                client: weights.get(client, 0.0) for client in self.config.clients
            }
            if all(value == 0.0 for value in normalized_weights.values()):
                normalized_weights = {client: 1.0 for client in self.config.clients}
            counts = _distribute_integer(total, normalized_weights)
            for client in self.config.clients:
                result.setdefault(client, {})[label] = counts.get(client, 0)
        return result

    def _quality_gate(self, meta: Dict[str, Any], label: str) -> Optional[str]:
        quality = meta.get("quality", {})
        missing_pct = float(quality.get("missing_pct", 100.0))
        if missing_pct > self.config.max_missing_pct:
            return (
                f"missing_pct {missing_pct:.2f} exceeds {self.config.max_missing_pct}"
            )
        jitter = float(quality.get("jitter_ms", float("inf")))
        if jitter > self.config.max_jitter_ms:
            return f"jitter_ms {jitter:.2f} exceeds {self.config.max_jitter_ms}"
        fs = float(meta.get("fs_hz", self.window_cfg.fs_hz))
        tolerance = self.window_cfg.fs_hz * self.config.fs_tolerance_pct
        if abs(fs - self.window_cfg.fs_hz) > tolerance:
            return f"fs_hz {fs:.2f} outside tolerance ±{tolerance:.2f}"
        if self.config.reject_resampled and bool(quality.get("resampled")):
            return "window resampled"
        return None

    def _ensure_paths(self, root: Path) -> Tuple[Path, Path]:
        raw_dir = root / "raw"
        rejects_dir = root / self.config.rejects_dir
        raw_dir.mkdir(parents=True, exist_ok=True)
        rejects_dir.mkdir(parents=True, exist_ok=True)
        return raw_dir, rejects_dir

    def _extract_timeline(
        self, client_id: str, meta: Dict[str, Any]
    ) -> Optional[List[Tuple[float, float, str]]]:
        timeline = meta.pop("timeline", None)
        if timeline is not None:
            parsed: List[Tuple[float, float, str]] = []
            for segment in timeline:
                if isinstance(segment, dict):
                    start = float(segment.get("start_ms", 0.0))
                    end = float(segment.get("end_ms", start))
                    label = str(segment.get("label", "healthy"))
                else:
                    try:
                        start, end, label = segment
                    except (ValueError, TypeError):
                        continue
                    start = float(start)
                    end = float(end)
                    label = str(label)
                if end < start:
                    end = start
                parsed.append((start, end, label))
            self._client_timelines[client_id] = parsed
        return self._client_timelines.get(client_id)

    def _label_from_timeline(
        self, meta: Dict[str, Any], timeline: List[Tuple[float, float, str]]
    ) -> Optional[str]:
        start_ms = float(meta.get("window_start_ts", 0.0))
        end_ms = float(meta.get("window_end_ts", start_ms))
        if end_ms <= start_ms:
            return None
        best_label = "healthy"
        best_overlap = 0.0
        for seg_start, seg_end, seg_label in timeline:
            overlap = max(0.0, min(end_ms, seg_end) - max(start_ms, seg_start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_label = seg_label
            elif overlap > 0.0 and math.isclose(
                overlap, best_overlap, rel_tol=1e-6, abs_tol=1e-3
            ):
                if best_label == "healthy" and str(seg_label).startswith("F"):
                    best_label = seg_label
        mid_sec = (start_ms + end_ms) / 2000.0
        logger.debug(
            "Timeline vote window=%s label=%s overlap=%.2fms mid=%.3fs",
            meta.get("window_id"),
            best_label,
            best_overlap,
            mid_sec,
        )
        return best_label

    def _write_reject(
        self, rejects_dir: Path, client_id: str, meta: Dict[str, Any], reason: str
    ) -> None:
        window_id = meta.get("window_id", f"noid_{int(time.time()*1000)}")
        payload = {
            "client_id": client_id,
            "window_id": window_id,
            "reason": reason,
            "quality": meta.get("quality"),
            "fs_hz": meta.get("fs_hz"),
            "timestamp": int(time.time() * 1000),
        }
        filename = f"{client_id}_{window_id}_{payload['timestamp']}.json"
        path = rejects_dir / filename
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

    def build(
        self,
        streams_by_client: Mapping[
            str,
            Union[
                Iterable[Mapping[str, Any]],
                Callable[[], Iterable[Mapping[str, Any]]],
            ],
        ],
        out_root: str,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        out_path = Path(out_root)
        out_path.mkdir(parents=True, exist_ok=True)
        summary: Dict[str, Any] = {
            "target_windows": dict(self.target_windows),
            "clients": {},
            "window_stride_seconds": self.window_stride_seconds,
            "window_duration_seconds": self.window_duration_seconds,
            "created_at": int(time.time()),
            "label_source": self.config.label_source,
        }
        if extra_meta:
            summary["meta"] = dict(extra_meta)
        total_written = 0
        total_rejected = 0

        extra_clients = set(streams_by_client.keys()) - set(self.schedulers.keys())
        if extra_clients:
            logger.warning(
                "Streams provided for unknown clients: %s",
                ", ".join(sorted(extra_clients)),
            )

        for client_id, scheduler in self.schedulers.items():
            client_root = out_path / client_id
            raw_dir, rejects_dir = self._ensure_paths(client_root)
            stream = streams_by_client.get(client_id)
            if stream is None:
                logger.warning("No stream provided for %s, skipping", client_id)
                continue
            if callable(stream):
                stream = stream()
            windows = to_windows(stream, self.window_cfg)
            client_stats = {
                "per_label": {label: 0 for label in self.config.label_ratios},
                "windows_written": 0,
                "windows_rejected": 0,
                "coverage_seconds": 0.0,
                "quality_hist": {
                    "missing_pct": {"count": 0, "sum": 0.0, "max": 0.0},
                    "jitter_ms": {"count": 0, "sum": 0.0, "max": 0.0},
                    "resampled": {"true": 0, "false": 0},
                },
            }
            summary["clients"][client_id] = client_stats
            for data, meta in windows:
                timeline_segments = self._extract_timeline(client_id, meta)
                label = None
                if self.config.label_source == "scheduler":
                    label = scheduler.next_label()
                    if label is None:
                        break
                elif self.config.label_source == "timeline":
                    if timeline_segments:
                        label = self._label_from_timeline(meta, timeline_segments)
                    if label is None:
                        label = meta.get("label_hint")
                    if label is not None:
                        consumed = scheduler.consume_label(label)
                        if not consumed:
                            logger.debug(
                                "Label %s not within remaining quota for client %s; proceeding without quota decrement",
                                label,
                                client_id,
                            )
                    else:
                        label = scheduler.next_label()
                        if label is None:
                            continue
                else:  # pragma: no cover - defensive
                    raise RuntimeError(
                        f"Unsupported label_source {self.config.label_source}"
                    )
                quality_reason = self._quality_gate(meta, label)
                if quality_reason:
                    self._write_reject(rejects_dir, client_id, meta, quality_reason)
                    client_stats["windows_rejected"] += 1
                    total_rejected += 1
                    continue

                meta = dict(meta)
                meta["label"] = label
                meta["client_id"] = client_id
                if label != "healthy":
                    meta.setdefault("failure_mode", label)
                mode_warning = None
                transformed = None
                if self.scaler:
                    if self.config.auto_fit_scaler:
                        try:
                            self.scaler.partial_fit(data, meta)
                        except Exception as exc:  # pragma: no cover - defensive
                            logger.warning(
                                "Scaler partial_fit failed for %s: %s", label, exc
                            )
                    try:
                        transformed = self.scaler.transform(data, meta)
                    except RuntimeError as exc:
                        mode_warning = str(exc)
                        logger.debug(
                            "Scaling fallback for %s %s: %s", client_id, label, exc
                        )

                if transformed is None:
                    transformed = np.asarray(data, dtype=np.float32)

                try:
                    write_window(
                        transformed,
                        meta,
                        str(raw_dir),
                        fmt=self.config.writer_format,
                        compress=self.config.writer_compress,
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    self._write_reject(
                        rejects_dir, client_id, meta, f"write_error: {exc}"
                    )
                    client_stats["windows_rejected"] += 1
                    total_rejected += 1
                    continue

                client_stats["per_label"].setdefault(label, 0)
                client_stats["per_label"][label] += 1
                client_stats["windows_written"] += 1
                client_stats["coverage_seconds"] += self.window_stride_seconds
                # update quality histogram aggregates
                q = meta.get("quality", {})
                missing = float(q.get("missing_pct", 0.0))
                jitter = float(q.get("jitter_ms", 0.0))
                resampled = bool(q.get("resampled"))
                mhist = client_stats["quality_hist"]["missing_pct"]
                jhist = client_stats["quality_hist"]["jitter_ms"]
                rhist = client_stats["quality_hist"]["resampled"]
                mhist["count"] += 1
                mhist["sum"] += missing
                mhist["max"] = max(mhist["max"], missing)
                jhist["count"] += 1
                jhist["sum"] += jitter
                jhist["max"] = max(jhist["max"], jitter)
                rhist["true" if resampled else "false"] += 1

                total_written += 1
                if mode_warning:
                    client_stats.setdefault("warnings", []).append(mode_warning)

            remaining = scheduler.total_remaining()
            if remaining > 0:
                logger.warning(
                    "Client %s stream ended before quota met (remaining=%d windows)",
                    client_id,
                    remaining,
                )
            client_stats["remaining"] = remaining

        summary["total_written"] = total_written
        summary["total_rejected"] = total_rejected
        summary["scaler_saved"] = False
        if self.scaler and self.config.auto_fit_scaler:
            try:
                self.scaler.save(str(out_path / "global_scaler.json"))
                summary["scaler_saved"] = True
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Failed to save scaler: %s", exc)
                summary["scaler_saved"] = False

        report_path = out_path / "builder_report.json"
        with report_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)
        logger.info(
            "Dataset builder completed. written=%d rejected=%d",
            total_written,
            total_rejected,
        )
        return summary
