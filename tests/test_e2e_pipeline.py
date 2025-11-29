from __future__ import annotations

import json
from pathlib import Path

from src.pipeline.dataset_builder import BuilderConfig, DatasetBuilder
from src.pipeline.scaling import WindowScaler
from src.pipeline.split import SplitConfig, split_dataset
from src.pipeline.windowing import load_cfg
from src.scripts.gen_synth import SynthArgs, build_streams


def test_e2e_pipeline(tmp_path):
    cfg = load_cfg("config/lab_config.yaml")
    args = SynthArgs(
        cfg="config/lab_config.yaml",
        out=None,
        hours=0.003,
        clients=1,
        seed=9,
        rpm=2800.0,
        load=0.7,
        teeth=6,
        label_source="timeline",
    )
    streams = build_streams(cfg, args)
    out_dir = tmp_path / "experiment"
    builder = DatasetBuilder(
        window_cfg=cfg,
        scaler=WindowScaler(),
        config=BuilderConfig(target_hours=args.hours, label_source="timeline"),
    )
    summary = builder.build(streams, out_root=str(out_dir))
    assert summary["total_written"] > 0

    report = json.loads((out_dir / "builder_report.json").read_text(encoding="utf-8"))
    assert "clients" in report and "total_written" in report

    split_dir = out_dir / "split"
    split_report = split_dataset(
        str(out_dir),
        str(split_dir),
        SplitConfig(
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            stratified=True,
            copy_mode="link",
        ),
    )
    assert "clients" in split_report
    for subset in ("train", "val", "test"):
        idx_path = split_dir / "client_01" / subset / "index.jsonl"
        assert idx_path.exists()
