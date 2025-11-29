from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.pipeline import split as split_mod
from src.pipeline.dataset_builder import BuilderConfig, DatasetBuilder
from src.pipeline.scaling import WindowScaler
from src.pipeline.split import SplitConfig, split_dataset
from src.pipeline.windowing import load_cfg
from src.scripts.gen_synth import SynthArgs, build_streams


def _prepare_dataset(tmp_path: Path, hours: float = 0.002):
    cfg = load_cfg("config/lab_config.yaml")
    args = SynthArgs(
        cfg="config/lab_config.yaml",
        out=None,
        hours=hours,
        clients=1,
        seed=55,
        rpm=2800.0,
        load=0.75,
        teeth=6,
        label_source="timeline",
    )
    streams = build_streams(cfg, args)
    builder = DatasetBuilder(
        window_cfg=cfg,
        scaler=WindowScaler(),
        config=BuilderConfig(target_hours=hours, label_source="timeline"),
    )
    out_dir = tmp_path / "dataset"
    builder.build(streams, out_root=str(out_dir))
    return out_dir, cfg


def test_split_stratified_and_indexes(tmp_path):
    dataset_root, _ = _prepare_dataset(tmp_path)
    split_dir = tmp_path / "split"
    report = split_dataset(
        str(dataset_root),
        str(split_dir),
        SplitConfig(
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            stratified=True,
            copy_mode="link",
        ),
    )
    assert "clients" in report
    for subset in ("train", "val", "test"):
        idx_path = split_dir / "client_01" / subset / "index.jsonl"
        assert idx_path.exists()


def test_split_link_fallback(tmp_path, monkeypatch):
    dataset_root, _ = _prepare_dataset(tmp_path)
    split_dir = tmp_path / "split_fallback"

    def fail_link(*args, **kwargs):
        raise OSError("simulated failure")

    monkeypatch.setattr(split_mod.os, "link", fail_link)
    split_dataset(
        str(dataset_root),
        str(split_dir),
        SplitConfig(
            train_ratio=0.8,
            val_ratio=0.1,
            test_ratio=0.1,
            stratified=False,
            copy_mode="link",
        ),
    )
    data_samples = list((split_dir / "client_01").rglob("*.npz"))
    assert data_samples, "copy fallback should produce files"
