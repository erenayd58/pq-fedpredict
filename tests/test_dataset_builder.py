from __future__ import annotations

import json
from pathlib import Path

from src.pipeline.dataset_builder import BuilderConfig, DatasetBuilder
from src.pipeline.scaling import WindowScaler
from src.pipeline.windowing import load_cfg
from src.scripts.gen_synth import SynthArgs, build_streams


def _make_args(
    hours: float = 0.001, seed: int = 101, label_source: str = "timeline"
) -> SynthArgs:
    return SynthArgs(
        cfg="config/lab_config.yaml",
        out=None,
        hours=hours,
        clients=1,
        seed=seed,
        rpm=2800.0,
        load=0.75,
        teeth=6,
        label_source=label_source,
    )


def test_dataset_builder_timeline_labels(tmp_path):
    cfg = load_cfg("config/lab_config.yaml")
    args = _make_args()
    streams = build_streams(cfg, args)
    builder = DatasetBuilder(
        window_cfg=cfg,
        scaler=WindowScaler(),
        config=BuilderConfig(target_hours=args.hours, label_source="timeline"),
    )
    out_dir = tmp_path / "dataset"
    summary = builder.build(streams, out_root=str(out_dir))
    assert summary["total_written"] > 0
    report = json.loads((out_dir / "builder_report.json").read_text(encoding="utf-8"))
    assert "clients" in report
    raw_dir = out_dir / "client_01" / "raw"
    with (raw_dir / "index.jsonl").open("r", encoding="utf-8") as handle:
        entry = json.loads(handle.readline())
    meta = json.loads((raw_dir / entry["meta_relpath"]).read_text(encoding="utf-8"))
    assert meta.get("label") in {"healthy", "F1", "F2", "F3", "F4", "F5", "F6"}


def test_dataset_builder_quality_gate(tmp_path):
    cfg = load_cfg("config/lab_config.yaml")
    args = _make_args()
    streams = build_streams(cfg, args)
    builder = DatasetBuilder(
        window_cfg=cfg,
        scaler=None,
        config=BuilderConfig(
            target_hours=args.hours,
            label_source="timeline",
            reject_resampled=True,
            max_missing_pct=100.0,
            auto_fit_scaler=False,
        ),
    )
    out_dir = tmp_path / "rejects"
    summary = builder.build(streams, out_root=str(out_dir))
    assert summary["total_rejected"] >= 0
    rejects = list((out_dir / "client_01" / "rejects").glob("*.json"))
    assert rejects
    reasons = {
        json.loads(path.read_text(encoding="utf-8"))["reason"] for path in rejects
    }
    assert any("window resampled" in r for r in reasons)
