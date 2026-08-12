# src/utils/log.py
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow


def init_mlflow(tracking_uri: str, experiment_name: str) -> None:
    """
    MLflow tracking hedefini ve deney adını ayarlayıp, gerekli klasörleri oluşturur.
    """
    # Yerel dosya yoluysa klasörü garanti et
    if (
        tracking_uri.startswith("./")
        or tracking_uri.startswith(".\\")
        or tracking_uri.startswith("file:")
        or "\\" in tracking_uri
    ):
        # ./experiments/mlruns gibi bir path olabilir
        local_dir = tracking_uri.replace("file:", "").strip()
        Path(local_dir).mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def start_run(run_name: Optional[str] = None, tags: Optional[Dict[str, str]] = None):
    """
    Koşu başlatır ve context manager döner:
    with start_run("ad") as run: ...
    """
    if run_name is None:
        run_name = f"run-{time.strftime('%Y%m%d-%H%M%S')}"
    return mlflow.start_run(run_name=run_name, tags=tags or {})


def log_params(params: Dict[str, Any]) -> None:
    """Parametreleri güvenli şekilde loglar (None değerleri eler)."""
    clean = {k: v for k, v in params.items() if v is not None}
    # sözlük/list gibi karmaşık tipleri string'e çevir
    for k, v in clean.items():
        if not isinstance(v, (str, int, float, bool)):
            clean[k] = str(v)
    mlflow.log_params(clean)


def log_metrics(metrics: Dict[str, float], step: Optional[int] = None) -> None:
    """Tek çağrıda birden fazla metrik loglar."""
    for k, v in metrics.items():
        if v is None:
            continue
        mlflow.log_metric(k, float(v), step=step if step is not None else None)


def log_artifact(path: str) -> None:
    """Tek bir dosyayı artefact olarak yükler."""
    if os.path.isfile(path):
        mlflow.log_artifact(path)


def log_artifacts(dir_path: str) -> None:
    """Bir klasördeki tüm dosyaları artefact olarak yükler."""
    if os.path.isdir(dir_path):
        mlflow.log_artifacts(dir_path)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Get or create a logger with the given name.

    Args:
        name: Logger name (typically __name__)
        level: Logging level (default: INFO)

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)

    # Only configure if not already configured
    if not logger.handlers:
        logger.setLevel(level)

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)

        # Formatter
        formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_handler.setFormatter(formatter)

        logger.addHandler(console_handler)
        logger.propagate = False

    return logger
