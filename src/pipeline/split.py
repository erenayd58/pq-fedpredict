from __future__ import annotations

"""
Dataset splitting utilities for PQ-FedPredict Labor Bench.

Quick smoke:
    python -c "from src.pipeline.split import SplitConfig, split_dataset; print(split_dataset('dataset/demo', 'dataset/demo_split'))"
"""

import json
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

SubsetName = str


@dataclass(frozen=True)
class SplitConfig:
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    stratified: bool = True
    copy_mode: str = "link"  # link | copy
    random_seed: int = 42


def _load_index(index_path: Path) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    with index_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def _prepare_subdirs(
    client_root: Path, subsets: Iterable[SubsetName]
) -> Dict[SubsetName, Path]:
    mapping: Dict[str, Path] = {}
    for subset in subsets:
        path = client_root / subset
        path.mkdir(parents=True, exist_ok=True)
        mapping[subset] = path
    return mapping


def _materialize(
    entry: Dict[str, Any],
    raw_root: Path,
    subset_root: Path,
    copy_mode: str = "link",
) -> Dict[str, Any]:
    data_rel = Path(entry["data_relpath"])
    meta_rel = Path(entry["meta_relpath"])
    dest_data = subset_root / data_rel
    dest_meta = subset_root / meta_rel
    dest_data.parent.mkdir(parents=True, exist_ok=True)
    dest_meta.parent.mkdir(parents=True, exist_ok=True)
    src_data = raw_root / data_rel
    src_meta = raw_root / meta_rel

    def _link_or_copy(src: Path, dst: Path) -> None:
        if copy_mode == "link":
            try:
                os.link(src, dst)
                return
            except OSError:
                pass
        shutil.copy2(src, dst)

    _link_or_copy(src_data, dest_data)
    _link_or_copy(src_meta, dest_meta)

    updated = dict(entry)
    updated["data_relpath"] = data_rel.as_posix()
    updated["meta_relpath"] = meta_rel.as_posix()
    return updated


def _assign_by_ratio(
    entries: List[Dict[str, Any]], ratios: Tuple[float, float, float]
) -> Dict[str, List[Dict[str, Any]]]:
    subsets = {"train": [], "val": [], "test": []}
    total = len(entries)
    if total == 0:
        return subsets
    counts = [
        int(np.floor(total * ratios[0])),
        int(np.floor(total * ratios[1])),
        int(np.floor(total * ratios[2])),
    ]
    diff = total - sum(counts)
    idx = 0
    order = ["train", "val", "test"]
    while diff > 0:
        counts[idx % 3] += 1
        diff -= 1
        idx += 1
    boundaries = {
        "train": counts[0],
        "val": counts[0] + counts[1],
        "test": total,
    }
    for i, entry in enumerate(entries):
        if i < boundaries["train"]:
            subsets["train"].append(entry)
        elif i < boundaries["val"]:
            subsets["val"].append(entry)
        else:
            subsets["test"].append(entry)
    return subsets


def _group_by_label(entries: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        label = entry.get("label", "unknown")
        grouped[label].append(entry)
    return grouped


def _write_index(path: Path, entries: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(
                json.dumps(
                    entry, ensure_ascii=False, separators=(",", ":"), sort_keys=True
                )
            )
            handle.write("\n")


def split_dataset(
    dataset_root: str, output_root: str, config: SplitConfig = SplitConfig()
) -> Dict[str, Any]:
    dataset_path = Path(dataset_root)
    output_path = Path(output_root)
    output_path.mkdir(parents=True, exist_ok=True)
    ratios = (config.train_ratio, config.val_ratio, config.test_ratio)
    report: Dict[str, Any] = {
        "ratios": {
            "train": config.train_ratio,
            "val": config.val_ratio,
            "test": config.test_ratio,
        },
        "clients": {},
    }
    for client_dir in dataset_path.iterdir():
        if not client_dir.is_dir():
            continue
        raw_dir = client_dir / "raw"
        index_path = raw_dir / "index.jsonl"
        if not index_path.exists():
            continue
        entries = _load_index(index_path)
        if not entries:
            continue
        subsets_output = _prepare_subdirs(
            output_path / client_dir.name, ("train", "val", "test")
        )
        grouped = (
            _group_by_label(entries) if config.stratified else {"__all__": entries}
        )
        subset_buckets: Dict[str, List[Dict[str, Any]]] = {
            "train": [],
            "val": [],
            "test": [],
        }
        for label, label_entries in grouped.items():
            label_entries.sort(key=lambda item: item.get("window_start_ts", 0))
            labeled_split = _assign_by_ratio(label_entries, ratios)
            for subset_name, records in labeled_split.items():
                subset_buckets[subset_name].extend(records)
        client_report = {
            "train": {"windows": 0, "hours": 0.0, "class_distribution": {}},
            "val": {"windows": 0, "hours": 0.0, "class_distribution": {}},
            "test": {"windows": 0, "hours": 0.0, "class_distribution": {}},
        }
        for subset_name, records in subset_buckets.items():
            subset_root = subsets_output[subset_name]
            materialized: List[Dict[str, Any]] = []
            class_counter: Dict[str, int] = defaultdict(int)
            total_seconds = 0.0
            for entry in records:
                updated = _materialize(
                    entry, raw_dir, subset_root, copy_mode=config.copy_mode
                )
                materialized.append(updated)
                class_counter[entry.get("label", "unknown")] += 1
                fs = entry.get("fs_hz") or entry.get("fs")
                fs = float(fs) if fs else 1.0
                n_samples = int(entry.get("n_samples", 0))
                total_seconds += n_samples / fs if fs else 0.0
            _write_index(subset_root / "index.jsonl", materialized)
            client_report[subset_name]["windows"] = len(materialized)
            client_report[subset_name]["hours"] = total_seconds / 3600.0
            total_subset = sum(class_counter.values()) or 1
            client_report[subset_name]["class_distribution"] = {
                label: count / total_subset
                for label, count in sorted(class_counter.items())
            }
        report["clients"][client_dir.name] = client_report

    report_path = output_path / "split_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
    return report
